"""pickplace: pick -> carry -> place -> release (-> home) step chains for reference plans.

A thin, plan-local composition of the PUBLIC library (no new control law, nothing read from the simulator):
grasp family `grasp_steps` (hoigenbench.grasp.select) -> skills.transport.Carry (one blended carry of the OBJECT frame
to a hover pose over the spot) -> skills.transport.Place (descent until the support carries the object) -> the
family's release -> skills.reach.Home. Reads only info / obs / ctx.kin.

API (all inside `Policy.build(self, info, ctx)`):

    from _lib import pickplace as PP
    a = PP.pick_place(ctx, "juice", "L", xy=(0.0, 0.25), surface_z=0.748)             # object set down at xy
    b = PP.pick_place(ctx, "apple", "L", xy=(0.05, 0.28), surface_z=0.748, after=a.last)
    return Plan(*a.steps, *b.steps)

pick_place(ctx, name, side, *, xy, surface_z=None, R=None, yaw_deg=None, hover_dz=0.08, catalog=None, family=None,
           tune=None, prefix=None, after=None, overlap_s=0.2, T_carry=None, carry_kw=None, place_kw=None,
           home=True, T_home=1.5, home_kw=None, on_fail_skip=True) -> PickPlace
  name        the scene object's name (info["constants"]["objects"][name]).
  side        "R" | "L".
  xy          (x, y) world of the object FRAME origin at the set-down, or a callable ctx -> (x, y).
  surface_z   world z of the support's top at xy (None: the scene's support height there).
  R / yaw_deg the object's orientation at the hover pose: R = a 3x3 world rotation of the object frame; yaw_deg = its
              rest attitude turned to this heading about z; neither = the orientation it has when grasped (level).
              With R given and not the rest attitude, Place runs with upright=False (it keeps R down to the support).
  hover_dz    height of the object frame over surface_z at the end of the carry (the descent is Place's).
  catalog     catalog entry name (default: the scene object's "catalog" constant).
  family      grasp family ("power" | "precision" | "flat" | ...); None = select.choose for intent "lift-hold-place".
  tune        family TUNE overrides (also "container_keep_outs").
  prefix      step-name prefix; REQUIRED to be unique when one hand runs the helper more than once (default: name).
  after       name of the step this chain starts after (None: at once).
  home        append Home(side) after the release (False when the hand goes straight on to another pick).
  on_fail_skip a failed step of this chain skips the rest of THIS chain (and its release / home still run), so a plan
              with several objects goes on to the next one.
PickPlace fields: steps (list[Step]), first / grasped / carried / placed / released / last (step names), family, meta.
  Start another hand's or object's chain with after=<pp>.last (hand home) or <pp>.placed (object down, hand still on).

carry_place(ctx, name, side, *, after, key, ...) -> (steps, placed): only the carry + place of an object some other
  steps already hold (e.g. your own grasp skill); `key` = the blackboard key to set when the hold should end.

feasible(ctx, side, pose, hand_q=None, obj=None, trunk=False) -> (ok, pos_err_m): plan-time IK of a wrist pose (kin.Pose),
  with the default keep-outs; use it to choose between candidate poses before building steps.

Status (2026-11-21):
  * PinchPickPlace + PinchShape + top_pinch(es) (second half of this file) is the part that WORKS: pack_lunch_bag,
    official start, juice box (64 x 40 x 103 mm, 0.21 kg), left hand, pinch from above across the 40 mm faces, carried
    12 cm and set down upright, unassisted, audit OK; grip 4.5-5.0 x the weight; 2 mm from the goal at touch-down,
    ~15 mm after the release. ONE object, ONE hand, ONE start. Not yet run: right hand, held-out starts, a turned goal
    (goal R != start R), a set-down inside a container, widths > 113 mm (the hand's limit here), spheres (the apple
    was knocked off the table: use another grasp), thin flat objects lying on a table (no finger gets under).
  * pick_place / carry_place (family wrapper, first half) only compose library steps: on the two objects tried the
    FAMILY grasp failed (juice box: legacy wrap toppled it; plate: legacy slab lost it at the lift). Use them only for
    objects whose family grasp is known to work (select.rank(catalog entry) != legacy).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

from hoigenbench.grasp import api as gapi
from hoigenbench.grasp import select
from hoigenbench.grasp.protocol import SetFlag
from hoigenbench.skills.executor import Skip, Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import Home
from hoigenbench.skills.transport import Carry, Place


def rz(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def frozen(key: str, fn):
    """goal(ctx) computed once (first use) and cached on the blackboard: a carry goal must not move while it runs."""
    def goal(c):
        bb = c.blackboard
        if key not in bb:
            bb[key] = fn(c)
        return bb[key]
    return goal


def catalog_of(ctx, name: str, catalog: str | None = None) -> dict:
    if catalog is None:
        o = ctx.info["constants"]["objects"][name]
        catalog = o.get("catalog") or o.get("catalog_name") or (o.get("params") or {}).get("catalog")
        if catalog is None:
            raise KeyError(f"{name}: no 'catalog' constant; pass catalog=")
    return gapi.catalog_object(catalog)


def feasible(ctx, side: str, pose: Pose, hand_q: dict | None = None, obj: str | None = None, trunk: bool = False):
    """Plan-time IK of a wrist pose from the current posture with the default keep-outs -> (ok, position error m)."""
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    ko = kin.default_keep_outs(ctx.scene, side, grasp=obj) if obj else kin.default_keep_outs(ctx.scene, side)
    sol = kin.solve(side, pose, trunk=trunk, keep_out=ko, hand_q=hand_q, iters=200, restarts=True)
    kin.sync(ctx.obs["mj_qpos"])
    return bool(sol.ok), float(sol.pos_err_m)


@dataclass
class PickPlace:
    steps: list
    first: str
    grasped: str
    carried: str
    placed: str
    released: str
    last: str
    family: str = ""
    meta: dict = field(default_factory=dict)


def _hover_goal(name, xy, surface_z, R, yaw_deg, hover_dz):
    def goal(c):
        p = np.asarray(xy(c) if callable(xy) else xy, float)[:2]
        z = float(surface_z) if surface_z is not None else float(c.scene.support_z(p))
        if R is not None:
            Rg = np.asarray(R, float)
        elif yaw_deg is not None:
            Rg = rz(yaw_deg)
        else:
            Ro = np.asarray(c.scene.obj(name).R, float)
            Rg = rz(math.degrees(math.atan2(Ro[1, 0], Ro[0, 0])))
        return Pose(np.array([p[0], p[1], z + hover_dz]), Rg)
    return goal


def carry_place(ctx, name: str, side: str, *, after: str, key: str | None, xy, surface_z=None, R=None, yaw_deg=None,
                hover_dz: float = 0.08, prefix: str | None = None, T_carry: float | None = None,
                carry_kw: dict | None = None, place_kw: dict | None = None, on_fail_skip: bool = True):
    """Carry + Place of an object that is already held (see the module docstring). Returns (steps, placed step name);
    with `key`, a flag step that sets ctx.blackboard[key] follows the place and ITS name is returned."""
    P = prefix or name
    upright = R is None
    if R is not None:
        Rm = np.asarray(R, float)
        upright = bool(abs(Rm[2, 2] - 1.0) < 1e-6)
    ck = {"hold_T": 0.0, "obj_integrate": "slip", **(carry_kw or {})}
    pk = {"T": 0.6, "upright": upright, "obj_integrate": "slip", **(place_kw or {})}
    spot = (lambda c: np.asarray(xy(c) if callable(xy) else xy, float)[:2])
    st = [Step(f"{P}_carry", Carry(side, name, goal=frozen(f"{P}_hover", _hover_goal(name, xy, surface_z, R, yaw_deg, hover_dz)),
                                   T=T_carry, **ck), lane=side, after=after, overlap_s=0.2),
          Step(f"{P}_place", Place(side, name, spot_xy=frozen(f"{P}_spot", spot), surface_z=surface_z, **pk), lane=side,
               after=f"{P}_carry", overlap_s=0.2)]
    last = f"{P}_place"
    if key:
        st.append(Step(f"{P}_flag", SetFlag(key), lane="flags", after=last))
        last = f"{P}_flag"
    if on_fail_skip:
        for s in st:
            s.on_fail = Skip()
    return st, last


def pick_place(ctx, name: str, side: str, *, xy, surface_z=None, R=None, yaw_deg=None, hover_dz: float = 0.08,
               catalog: str | None = None, family: str | None = None, tune: dict | None = None,
               prefix: str | None = None, after: str | None = None, overlap_s: float = 0.2,
               T_carry: float | None = None, carry_kw: dict | None = None, place_kw: dict | None = None,
               home: bool = True, T_home: float = 1.5, home_kw: dict | None = None,
               on_fail_skip: bool = True) -> PickPlace:
    """See the module docstring."""
    P = prefix or name
    cat = catalog_of(ctx, name, catalog)
    fam, gs = select.grasp_steps(cat, name, side, ctx, intent="lift-hold-place", family=family, tune=tune, prefix=P)
    st = list(gs.all_steps()) if hasattr(gs, "all_steps") else list(gs.steps)
    first = st[0].name
    if after is not None:
        st[0].after = after
        st[0].overlap_s = overlap_s
    grasped = gs.grasped(side)
    cp, flag = carry_place(ctx, name, side, after=grasped, key=gapi.release_key(name, P), xy=xy, surface_z=surface_z, R=R,
                           yaw_deg=yaw_deg, hover_dz=hover_dz, prefix=P, T_carry=T_carry, carry_kw=carry_kw,
                           place_kw=place_kw, on_fail_skip=False)
    rel = list(gs.release(flag))
    released = [s.name for s in rel if s.lane == side][-1]
    steps = st + cp + rel
    last = released
    if home:
        steps.append(Step(f"{P}_home", Home(side, T=T_home, **(home_kw or {})), lane=side, after=released, overlap_s=0.2))
        last = f"{P}_home"
    if on_fail_skip:
        for s in steps:
            if s.lane == side and getattr(s, "on_fail", None) is None:
                s.on_fail = Skip()
    return PickPlace(steps=steps, first=first, grasped=grasped, carried=f"{P}_carry", placed=f"{P}_place",
                     released=released, last=last, family=fam,
                     meta={"grasp_type": gs.grasp_type, **(gs.meta or {})})


# ======================================================================================================================
# Pad pinch pick-and-place in one blended movement: for objects no grasp family serves (boxes, slabs held
# across their thickness, anything taken "between the thumb and the fingers").
#
#   shape = PP.PinchShape.of(ctx, "R")                     # thumb pad opposing the four finger pads, by aperture (FK)
#   step  = Step("juice_pp", PP.PinchPickPlace("L", "juice",
#                grasp=lambda c: PP.top_pinch(c, "juice", across="y", depth=0.025),   # where / how to pinch (world)
#                goal=lambda c: Pose(np.array([0.0, 0.25, 0.748]), np.eye(3))),       # OBJECT frame at the set-down
#                lane="L")
#   then Home(side). The skill claims the arm and the hand from the reach to the retreat.
#
# grasp(ctx) -> dict(c=pinch centre (world), u=unit vector thumb pad -> finger pads, a=unit approach direction (the way
#   the hand comes onto the object, e.g. down), w=the object's width between the pads); `u` may be flipped by the skill
#   (flip=True default) when the other way round solves better.
# goal(ctx) -> kin.Pose of the object FRAME when it is set down (z = where its frame origin rests).
# Movement: reach (through a pre pose `pre` back along a) -> pads close until the summed pad force is
#   grip_load x the weight -> ONE spline through lift / apex / hover (no stop) -> a guarded descent that ends when the
#   support carries the object -> open -> retreat. With servo=True the hover is corrected once from the MEASURED object
#   pose (obs), as a person looks where the thing is before setting it down. Arm targets come from plan-time IK
#   (ctx.kin) of wrist poses computed from the scene constants / obs; hand shapes come from FK. No simulator state.
# ======================================================================================================================
from hoigenbench.skills import motion as _M                                    # noqa: E402
from hoigenbench.skills.context import Skill, Status                           # noqa: E402
from hoigenbench.skills.reach import commanded, grip_effort, hand_forces, write  # noqa: E402
from hoigenbench.skills.transport import support_force_ext                     # noqa: E402

_SN = {"R": "RightHand", "L": "LeftHand"}
_FING = ("index", "middle", "ring", "little")
_PADB = {"index": "Index4_pad", "middle": "Middle4_pad", "ring": "Ring4_pad", "little": "Pinky4_pad"}
# shape variables and their NATURAL bounds (rad): thumb IP / MCP <= ~30 deg (Hume 1990 functional range; no
# strongly flexed or hyperextended thumbs), long fingers MCP 10-75 deg with a gentle curl (pad pinch, not a hook)
_VARS = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex", "f_mcp_flex", "f_curl")
_LO = np.array([0.0, 0.3, 0.3, 0.0, 0.0, 0.15, 0.15])
_HI = np.array([1.2, 1.36, 1.4, 0.5, 0.5, 1.3, 1.1])
_X0 = np.array([0.5, 1.0, 0.9, 0.3, 0.3, 0.8, 0.5])
# PinchPickPlace(hold=...) defaults. Forces are N per SIDE of the pinch (thumb / the opposing fingers together).
# N_min 2 N (light objects are held with a few newtons), margin 1.8 x the friction need (precision-grip safety margins
# 1.3-2, Johansson & Westling 1984), N_max 15 N (maximal tip / three-jaw pinch 45-100 N, Mathiowetz 1985: well inside),
# mu 0.8 (the pads' model friction is 1.13: conservative), spread 9 mm (measured thumb-to-finger contact offset on a
# handle), deep 12 mm of squeeze past the shape's smallest aperture, look 0.3 s ahead along the carry, clock >= 0.3.
_HOLD = {"N_min": 2.0, "N_max": 15.0, "margin": 1.8, "mu": 0.8, "spread": 0.009, "effort": 0.5, "k": 1.2e-2, "k_open": 2e-3,
         "rate": 0.04, "deep": 0.012, "look": 0.3, "slow": 0.3, "slow_lo": 1.0, "slow_hi": 1.3,
         "reflex": {"mm": 1.5, "deg": 2.0, "gain": 1.3, "T": 0.4}, "com": None, "log": None,
         # pads (opt-in; None = unchanged) = N: a CONFORMING close: every pad of the pinch (the thumb and each of
         # the `fingers` opposing pads) has to carry >= pads N on the object before the carry starts (or pads_T s more
         # pass: mark hold_close timeout=True). Once one opposing pad is on, each finger whose pad is short of
         # max(pads, pads_share x the fingers' equal share) flexes on at its own MCP (pads_k rad/s per N short, at most
         # pads_rate rad/s and pads_dq rad past the shape) until it presses too, as a hand's fingers each close until
         # they touch; the same floor is kept per pad through the carry. Why: a two-pad contact cannot resist a moment
         # about its own axis (a handle drawn before the third pad landed swung 25 deg in 0.8 s, utensils_in_drawer), and the
         # common aperture alone cannot land a pad that sits 10 mm behind its neighbour (a dev run: thumb + index at 11 N,
         # middle 0.9 N). 1 N = a light touch, under the 2 N side minimum.
         "pads": None, "pads_T": 2.0, "pads_share": 0.5, "pads_k": 0.4, "pads_rate": 0.5, "pads_dq": 0.6}


def _is_hand(n: str) -> bool:
    return any(f in n for f in ("thumb", "index", "middle", "ring", "little"))


def _idle_relax_cfg(kw: dict):
    """keep_out_kw["trunk"]'s idle part when it asks for "relax" (kin.trunk_keep_outs), else None."""
    t = (kw or {}).get("trunk")
    if not isinstance(t, dict):
        return None
    i = t.get("idle")
    if i in ("relax", "hold"):
        return {"relax": True if i == "relax" else "hold"}
    if isinstance(i, dict) and i.get("relax"):
        return dict(i)
    return None


class PinchShape:
    """Thumb pad opposing the finger pads; one posture per aperture (m between the thumb pad and the mean finger pad),
    solved on the policy's private kinematic copy and cached per side on the blackboard (PinchShape.of)."""
    GRID = np.arange(0.005, 0.1251, 0.01)

    # the shape's thumb bounds vs the hand's joint ranges. The fixed bounds (_HI) allowed thumb CMC
    # abduction up to 78 deg; hand v3's range ends at 60.8, so every aperture >= 35 mm was planned 4-17 deg past what
    # the hand can do (the thumb pad then lands ~2 cm from the planned spot: milk_to_fridge).
    #   in_range=None  -> IN_RANGE (module default; env HGB_PINCHSHAPE_RANGE = "legacy" | "range" | "natural" for A/B)
    #   "legacy"       the fixed bounds alone (the original behaviour)
    #   "range"        bounds clipped to the model's joint + actuator range (apertures <= 25 mm come out as before)
    #   "natural"      as "range", and the thumb CMC joints keep NATURAL_FRAC of their range clear of each end
    #                  (abduction <= ~52 deg: the thumb is not parked on its abduction limit; a natural thumb is not held
    #                  at its end of range; tools/posture_report.py: L3 references hold CMC abduction within 10 % of
    #                  its end 40-90 % of the time)
    IN_RANGE = "legacy"
    NATURAL_FRAC = 0.10

    @classmethod
    def of(cls, ctx, side: str, tip: bool = False, in_range: str | None = None, level: bool = False) -> "PinchShape":
        mode = cls._mode(in_range)
        key = (f"pp_pinchshape_{side}" + ("_tip" if tip else "") + ("" if mode == "legacy" else f"_{mode}")
               + ("_level" if level else ""))
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side, tip=tip, in_range=mode, **({"level": True} if level else {}))
        return ctx.blackboard[key]

    @classmethod
    def _mode(cls, in_range) -> str:
        import os
        mode = in_range or os.environ.get("HGB_PINCHSHAPE_RANGE", "") or cls.IN_RANGE
        if mode not in ("legacy", "range", "natural"):
            raise ValueError(f"PinchShape in_range={mode!r} ('legacy' | 'range' | 'natural')")
        return mode

    def _range_bounds(self, lo, hi):
        """The shape bounds clipped to the hand's own joint / actuator ranges (mode "range" / "natural")."""
        k = self.ctx.kin
        lo, hi = lo.copy(), hi.copy()
        for j, v in enumerate(_VARS[:5]):
            i = k.index.get(f"{self.side}_{v}")
            if i is None:
                continue
            jl, jh = max(float(k.jlo[i]), float(k.alo[i])), min(float(k.jhi[i]), float(k.ahi[i]))
            if not (np.isfinite(jl) and np.isfinite(jh)):
                continue
            mg = self.NATURAL_FRAC * (jh - jl) if (self.in_range == "natural" and "cmc" in v) else 0.0
            hi[j] = min(hi[j], jh - mg)
            lo[j] = min(max(lo[j], jl + (mg if v != "thumb_cmc_flex" else 0.0)), hi[j])
        return lo, hi

    def __init__(self, ctx, side: str, tip: bool = False, in_range: str | None = None, level: bool = False):
        from scipy.optimize import minimize
        # level (opt-in; False = unchanged): the MIDDLE pad is brought level with the index pad along the pinch
        # axis by extra middle-MCP flexion alone (default shape at 3 mm: the middle pad is 10 mm behind the index pad,
        # so a thin handle is first held by thumb + index only = a pivot; utensils: the fork turned 25 deg in the
        # hand in the first 0.8 s of the draw, before the squeeze brought the middle pad on). The frame (c, u, a) and
        # every other joint are the default shape's (an attempt that re-derived the frame: plan IK 62-190 mm).
        self.level, self._dm = False, None
        # tip (opt-in): the thumb pad opposes the INDEX pad alone (a tip pinch, the middle finger tucked); default:
        # the mean of the index and middle pads (on a 26 mm block tilted 35 deg the middle pad sat 10-16 mm higher, so the
        # index alone held it, off-centre at the face's edge, and it slipped out during the carry)
        self.side, self.ctx, self.tip = side, ctx, tip
        self.in_range = self._mode(in_range)
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        lo, hi = _LO.copy(), _HI.copy()
        if self.in_range != "legacy":
            lo, hi = self._range_bounds(lo, hi)
        if tip:
            # the thumb's CMC abduction stalls ~11 deg short of a 70 deg command (passive / actuator limit: measured 58.7,
            # and 61 vs 70 on the plush): the tip shape keeps it <= 55 deg, so the pads land where planned
            hi[1] = min(hi[1], math.radians(55.0))
        x0 = np.clip(_X0, lo, hi)
        xs, prev = [], x0.copy()
        for w in self.GRID:
            def cost(x, w=w, prev=prev):
                T, F, tn, fn = self._fk(x)[:4]
                d = F - T
                n = float(np.linalg.norm(d))
                u = d / (n + 1e-9)
                return (400.0 * (n - w) ** 2 + 0.3 * (1 - tn @ u) + 0.3 * (1 + fn @ u)
                        + 0.02 * float(np.sum(((x - x0) / (_HI - _LO)) ** 2))
                        + 0.05 * float(np.sum(((x - prev) / (_HI - _LO)) ** 2)))
            r = minimize(cost, prev, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 200})
            xs.append(r.x)
            prev = r.x
        self.xs = np.array(xs)
        self.w_real = np.array([float(np.linalg.norm(self._fk(x)[1] - self._fk(x)[0])) for x in self.xs])
        if level and not tip:
            from scipy.optimize import minimize_scalar
            dm = []
            for x in self.xs:
                T, F = self._fk(x)[:2]
                u = (F - T) / np.linalg.norm(F - T)

                def gap(d, x=x, u=u):
                    self._fk(x, dm=float(d))
                    return float((self._im[1] - self._im[0]) @ u) ** 2
                dm.append(float(minimize_scalar(gap, bounds=(-0.2, 0.7), method="bounded", options={"xatol": 1e-4}).x))
            o = np.argsort(self.xs[:, 5] + self.xs[:, 6])
            self._dm = ((self.xs[:, 5] + self.xs[:, 6])[o], np.array(dm)[o])
            self.level = True
        ctx.kin.sync(self.q0)

    def _q(self, x, fingers: int = 4, dm: float | None = None) -> dict:
        s = self.side
        q = {f"{s}_{n}": float(v) for n, v in zip(_VARS[:5], x[:5])}
        if dm is None:
            dm = float(np.interp(x[5] + x[6], *self._dm)) if getattr(self, "level", False) else 0.0
        for i, f in enumerate(_FING):
            # fingers beyond `fingers` (ring / little on a narrow object) are tucked into the palm, out of the way
            q[f"{s}_{f}_mcp_flex"] = float(x[5]) if i < fingers else 1.35
            q[f"{s}_{f}_curl"] = float(x[6]) if i < fingers else 1.7
            q[f"{s}_{f}_mcp_abd"] = 0.0
        if dm and fingers >= 2:
            q[f"{s}_middle_mcp_flex"] += dm
        return q

    def _fk(self, x, dm: float = 0.0):
        k, s = self.ctx.kin, _SN[self.side]
        k.sync(self.q0)
        k.set_commanded(self._q(x, dm=dm))
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        loc = lambda p: W.R.T @ (p - W.p)
        T, T3 = loc(k.body_pose(s + "Thumb3_pad").p), loc(k.body_pose(s + "Thumb3").p)
        I, I4 = loc(k.body_pose(s + "Index4_pad").p), loc(k.body_pose(s + "Index4").p)
        Mi = loc(k.body_pose(s + "Middle4_pad").p)
        F = I if getattr(self, "tip", False) else 0.5 * (I + Mi)
        self._im = (I, Mi)                         # the two pads, for row()
        tn, fn = (T - T3), (I - I4)
        return T, F, tn / (np.linalg.norm(tn) + 1e-9), fn / (np.linalg.norm(fn) + 1e-9)

    def x(self, w: float) -> np.ndarray:
        w = float(np.clip(w, self.w_real[0], self.w_real[-1]))
        return np.array([np.interp(w, self.w_real, self.xs[:, j]) for j in range(self.xs.shape[1])])

    def q(self, w: float, fingers: int = 4) -> dict:
        """Hand targets with the pads `w` apart (clipped to what the hand can do: see w_real); `fingers` = how many long
        fingers oppose the thumb (index first), the others tucked."""
        return self._q(self.x(w), fingers)

    def frame(self, w: float):
        """(centre between the pads, unit thumb -> fingers, unit approach) in the wrist frame at aperture w."""
        T, F = self._fk(self.x(w))[:2]
        self.ctx.kin.sync(self.q0)
        u = (F - T) / np.linalg.norm(F - T)
        c = 0.5 * (T + F)
        a = c - (c @ u) * u
        return c, u, a / np.linalg.norm(a)


def _shape_row(shape, w: float):
    """The finger ROW of a pinch shape at aperture w, in the plane across its pinch axis: (r_a, r_b) m = the
    index pad -> middle pad offset along the shape's approach a and along u x a (PinchShape, right hand, 3 mm: -6.1,
    -23.0 mm: the row is 14.7 deg off u x a, pitch 23.8 mm)."""
    x = shape.x(w)
    lv = getattr(shape, "_dm", None)
    shape._fk(x, **({"dm": float(np.interp(x[5] + x[6], *lv))} if lv is not None else {}))
    I, Mi = shape._im
    shape.ctx.kin.sync(shape.q0)
    _, ul, al = shape.frame(w)
    r = Mi - I
    return float(r @ al), float(r @ np.cross(ul, al))


def handle_pinch(ctx, side: str, c, u, axis, w: float, *, fingers: int = 2, tip: bool = False, shape=None, toward=None,
                 row_deg: float = 0.0, width: float | None = None) -> dict:
    """(opt-in): the THIN-HANDLE pinch = a grasp for PinchPickPlace(grasp=...) on the two FACES of a flat handle
    (utensil, key, ruler, toothbrush; faces `w` m apart, normal `u` = thumb -> fingers, world) with the finger row laid
    ALONG the handle's `axis` (world): the index and the middle pad sit one behind the other on the face's centre line
    and the thumb opposes between them (a three-jaw chuck on the flat), so the handle cannot pivot about the pinch axis
    (two pads 24 mm apart along the handle carry its moment as a force couple) and no pad sits on an edge. Why: with
    the row 41 deg off the axis the pads were +-7.7 mm off the centre line of a 13 mm handle = on its two edges; the
    index pad rolled round its edge when the fork turned horizontal and the fork swung 60 deg in the hand at any grip
    force (utensils_in_drawer dev runs). The approach `a` is not a free choice here: it is the
    hand's roll about the pinch axis that puts the row on the axis (the shape's row is ~15 deg off u x a), i.e. the
    fingers come ACROSS the handle. Of the two solutions (row along +axis / -axis) the one whose approach is nearer
    `toward` (world; default: from the wrist now to c) is taken. row_deg rolls the hand on from there (trade pad
    centring for reach: each pad is then pitch / 2 x sin(row_deg) off the centre line, returned as "pad_off"; keep it
    under half the face `width` less ~3 mm: a ValueError says so when `width` is given). The hand-in-object frame is
    rigid for the whole pick-and-place, so check the plan IK of the PLACE with it too (PinchPickPlace's plan mark)."""
    shape = shape or PinchShape.of(ctx, side, tip=tip)
    c, u, axis = np.asarray(c, float), np.asarray(u, float), np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    e1 = axis - (axis @ u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    ra, rb = _shape_row(shape, w)
    if toward is None:
        ctx.kin.sync(ctx.obs["mj_qpos"])
        toward = c - np.asarray(ctx.kin.wrist(side).p, float)
    toward = np.asarray(toward, float)
    best = None
    for sgn in (1.0, -1.0):
        th = math.atan2(-sgn * rb, sgn * ra) + math.radians(row_deg)
        a = math.cos(th) * e1 + math.sin(th) * e2
        if best is None or float(a @ toward) > float(best @ toward):
            best = a
    off = 0.5 * math.hypot(ra, rb) * abs(math.sin(math.radians(row_deg)))
    if width is not None and off > 0.5 * width - 0.003:
        raise ValueError(f"handle_pinch: row_deg {row_deg} puts the pads {off * 1e3:.1f} mm off the centre line of a "
                         f"{width * 1e3:.0f} mm face")
    return {"c": c, "u": u, "a": best, "w": float(w), "fingers": int(fingers), "pad_off": off}


def top_pinch(ctx, name: str, across: str = "y", depth: float = 0.02, along: float = 0.0, tilt_deg: float = 0.0,
              tilt_axis=None) -> dict:
    """A pinch from above on a box-like object standing on its support: pads on the two faces normal to the object's
    `across` axis ("x" | "y", object frame), `depth` below its top, `along` m off-centre on the other axis."""
    o = ctx.scene.obj(name)
    lo, hi = (np.asarray(v, float) for v in ctx.info["constants"]["objects"][name]["aabb"])
    i = "xyz".index(across)
    j = 1 - i
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    loc = 0.5 * (lo + hi)
    loc[2] = hi[2] - depth
    loc[j] += along
    a = np.array([0.0, 0.0, -1.0])
    if tilt_deg:                                  # the approach leaned about the pinch axis (the wrist toward the body)
        from hoigenbench.skills.motion import _exp
        a = _exp(math.radians(tilt_deg) * R[:, i]) @ a
    ext = float(hi[j] - lo[j])                    # the face's width: how many fingers fit on it (index pad ~18 mm pitch)
    return {"c": p + R @ loc, "u": R[:, i].copy(), "a": a, "w": float(hi[i] - lo[i]),
            "fingers": 2 if ext < 0.05 else (3 if ext < 0.075 else 4)}


def top_pinches(ctx, name: str, depth: float = 0.02, across=("y", "x"), tilts=(0.0, 20.0, -20.0)) -> list:
    """Candidates for PinchPickPlace(grasp=...): top_pinch over the given axes and approach tilts (the skill takes the
    first whose whole movement solves, both ways round)."""
    return [top_pinch(ctx, name, across=ax, depth=depth, tilt_deg=t) for ax in across for t in tilts]


def _wrist_pose(shape: PinchShape, w: float, c, u, a) -> Pose:
    cl, ul, al = shape.frame(w)
    u = np.asarray(u, float) / np.linalg.norm(u)
    a = np.asarray(a, float) - (np.asarray(a, float) @ u) * u
    a /= np.linalg.norm(a)
    A = np.stack([ul, al, np.cross(ul, al)], 1)
    B = np.stack([u, a, np.cross(u, a)], 1)
    R = B @ A.T
    return Pose(np.asarray(c, float) - R @ cl, R)


class PinchPickPlace(Skill):
    """See the section comment above. Events (ctx.mark, skill="pinch_pp"): plan, closed, lifted, servo, touch, released."""
    name = "pinch_pp"

    def __init__(self, side: str, obj: str, grasp, goal, *, flip: bool = True, pre: float = 0.09, open_margin: float = 0.035,
                 grip_load: float = 5.0, squeeze_max: float = 0.02, squeeze_rate: float = 0.03, k_grip: float = 2e-3, v_close: float = 0.08, apex: float = 0.10,
                 hover: float = 0.03, T_reach: float | None = None, T_carry: float | None = None, v_down: float = 0.06,
                 retreat: float = 0.07, servo: bool = True, trunk: bool = False, stiff_arm: float = 1.1,
                 keep_out_kw: dict | None = None, a_place=None, timeout_s: float = 14.0, seek: dict | None = None,
                 via=None, tip: bool = False, mid_frac: float = 0.5, mid_obj=None, trunk_trim: dict | None = None,
                 carry_servo: dict | None = None, trunk_hold=None, sync: bool = False, shape=None,
                 pad_grip=None, hold=None, effort: float | None = None):
        # effort (opt-in; None = unchanged): grip effort of the pinching digits (thumb + the shape's fingers),
        # written every tick from the reach on. Unchanged = whatever the hand had: 0.1 after an idle spell or a Home
        # (executor._relax_idle_hands), i.e. the pads close and hold at a tenth of the fingers' torque caps. hold=
        # sets its own (0.5) while it regulates; pad_grip defaults to 1.0 (PadForceGrip(effort=)).
        self.effort = effort
        self.side, self.obj, self.grasp, self.goal = side, obj, grasp, goal
        # hold (opt-in; None / False = unchanged) = True | {...}: the MEASURED-FORCE hold (see _hold_step below):
        # each side of the pinch (thumb / opposing fingers) is kept at N* = clip(margin x need, N_min, N_max), where
        # `need` is what friction has to carry: the object's weight + planned carry acceleration AND its moment about
        # the pinch (a utensil pinched 7 cm from its COM: 24 mNm when it turns horizontal), read ahead along the carry
        # spline (`look` s) and from the measured pose; the pads may close past the shape's smallest aperture (`deep`
        # m) so a thin object can be pressed at all; the carry's clock slows (never below `slow`) while the measured
        # force is short of the need, and on measured slip in the hand (`reflex`). Marks: hold_plan, hold.
        # STATUS (2026-11-24): the loop runs and tracks (utensils: 6-7.8 N per side where the old loop gave
        # 3-4 N), but it did NOT keep the fork: that loss is geometric (the index pad sits on the 13 mm handle's edge and
        # rolls round it; see the hold section below). Force alone does not fix a pad on an edge.
        self.hold = None if not hold else {**_HOLD, **(hold if isinstance(hold, dict) else {})}
        # shape (opt-in; None = unchanged): the pinch shape to use instead of PinchShape, e.g.
        # _lib/pulppinch.PulpShape.of(ctx, side, fingers=2) (pads flat, pulp to pulp), or a callable ctx -> shape.
        # pad_grip (opt-in; None / False = unchanged) = True | {...}: the hold is hoigenbench.skills.padgrip.
        # PadForceGrip (a loop on each side's MEASURED pad force, balanced, with grip-load coupling) instead of the
        # summed-force aperture loop below; the dict is PadForceGrip's keywords (N_min, N_max, margin, mu, lever, load,
        # stiff, ...). "closed" then needs both sides at >= 0.8 x their target for 0.15 s. Why: the summed loop let a
        # fork go in the fast middle of the carry (utensils_in_drawer: 3.7 / 1.8 / 0.7 N -> 0.4 N in 0.05 s).
        self.shape_arg = shape
        self.pad_grip = None if not pad_grip else (dict(pad_grip) if isinstance(pad_grip, dict) else {})
        # trunk_hold (opt-in; None / False = unchanged) = True | {...}: the trunk-HELD reach for goals the arm
        # reaches only with the trunk (utensils_in_drawer's lay 0-4 mm with / 19-250 mm without; hair_dryer's plug 0.4
        # mm at a 28 deg lean / 120 mm without). Implies trunk=True. At plan time ONE trunk posture is solved at the
        # grasp knot and ONE at the set-down knot (arm + trunk IK, the idle arm relaxed clear of the trunk); every knot
        # is then arm-only IK about its held trunk (pre / grasp: pick; mid: the blend; hover / down / retreat: place).
        # In the reach the idle arm moves clear first (min-jerk, T_idle) and the trunk follows on its own min-jerk
        # ramp (from `lead` s to the pre knot's time); in the carry the trunk ramps pick -> place inside the knot
        # spline. Every later re-solve (via, seek retarget, set-down servo) is arm-only about the COMMANDED trunk: no
        # trunk IK after start(). Why: with trunk=True alone each knot re-solved the trunk (swing), and the resting
        # idle forearm was pinned between Spine1 and the lap (65 N: the trunk stopped ~2 deg per joint short = 70 mm at
        # the hand). Keys: "at" "both" | "pick" | "place" (which knot's posture is solved; one = held for both),
        # "pick" / "place" {joint: rad} (given postures, e.g. the previous cycle's pp.hold["place"]: no solve),
        # "os" m (the pick trunk solved with the goal pushed this much further from the shoulder: arm slack),
        # "solve_kw" (kin.solve extras for the two trunk solves, e.g. trunk_limit_deg / trunk_bounds), "T_idle" s,
        # "lead" s, "upright" False | True | {joint: rad} (after the retreat the trunk ramps back to its posture at the
        # FIRST trunk-held skill's start (or the given one), the hand carried back with the shoulder, the idle arm
        # returning last), "T_up" s. keep_out_kw["trunk"] defaults to {"chair": True, "idle": "relax"} here. Marks:
        # trunk_hold (the plan: lean deg, IK errors) and knot (which = pick | place: the MEASURED wrist's error to the
        # planned knot at the reach / carry end, trunk lag deg).
        # "lean_deg" L | (L_pick, L_place): a GIVEN forward lean (seated; _lib/seatlean's split) instead of a free trunk
        # solve: the solve stays in a box about it (hair_dryer's plug: the free solve ends 88-170 mm short in a
        # side-bent posture, the 28 deg lean solves to < 1 mm).
        # "fix" (default {"T": 0.35, "max_deg": 10}; False = off): the leaning trunk shifts the seated pelvis and its
        # servos sag, so the hand arrives ~10-18 mm off a knot whose plan IK is 1-4 mm. In the last T s of the
        # reach (no seek) and of the carry the grasp / hover knot is re-solved ONCE, arm-only, about the MEASURED
        # trunk / root (trunk command held) and the rest of the movement blends onto it (min-jerk, no stop). With a
        # seek, seek["trunk"] defaults to True instead (the measured-trunk gate and retargets).
        self._th = None if not trunk_hold else (dict(trunk_hold) if isinstance(trunk_hold, dict) else {})
        if self._th is not None:
            trunk = True
            fx = self._th.get("fix", True)
            self._fix = None if fx is False else {"T": 0.35, "max_deg": 10.0, **(fx if isinstance(fx, dict) else {})}
            keep_out_kw = dict(keep_out_kw or {})
            keep_out_kw.setdefault("trunk", {"chair": True, "idle": "relax"})
        # sync (opt-in; new plans should set it): at DONE the side's ArmDriver is synced to this skill's last
        # command (pinch.sync_driver + its stale joint targets / rates dropped), so the next driver skill (Home, Reach)
        # starts from here. Without it the next Home snapped toward the posture the driver last commanded itself
        # (toys_in_lidded_bin: hand 13 cm in 0.1 s, RightArm-Chest 705 N).
        self.sync = bool(sync)
        # trunk_trim (opt-in; None = unchanged) = {"ki" 1/s 3, "max_deg" 5, "v_gate" deg/s 6, "freeze" phases
        # ("close", "open")}: an integral trim on each trunk joint's command so the MEASURED joint settles on its knot
        # (the leaning trunk's servos sag ~1.3 deg per joint = 7-9 cm at the hand, toys_in_lidded_bin). It
        # integrates knot - measured only while that joint's knot moves slower than v_gate (not the tracking lag of a
        # moving trunk) and never in the frozen phases (the closing hand must not be moved under the object).
        self.trunk_trim = trunk_trim
        # carry_servo (opt-in; None = unchanged) = {"at": fractions of the carry (0.45, 0.7), "gain" 0.8, "max" m
        # 0.08}: at those times the object's MEASURED position is compared with where the commanded joints would hold it
        # (FK of the command, the object at its designed place in the hand); the hover knot is re-solved shifted by
        # gain x that error and the rest of the carry blends onto it (min-jerk, no stop). Why: the leaning trunk and the
        # loaded arm track 4-9 cm off their knots, and the correction at the hover came too late for an opening with
        # 1-3 cm of room (toys_in_lidded_bin: the plush met the lid / the wall top before the hover).
        self.carry_servo = None if carry_servo is None else {"at": (0.45, 0.7), "gain": 0.8, "max": 0.08, **carry_servo}
        # mid_frac (opt-in; 0.5 = unchanged): where the carry's apex knot lies between the grasp and the hover pose
        # (horizontally). A small value = lift first, then across (one blended movement): an object picked up beside a
        # container's wall and carried over it (toys_in_lidded_bin's blocks, 7 cm from a 20 cm wall) otherwise cuts
        # through the wall (the straight blend is at 45 % of its rise when it crosses the wall: fingers on it, 18-43 N).
        self.mid_frac = mid_frac
        # mid_obj (opt-in; None = unchanged): callable ctx -> (x, y) world: where the OBJECT is at the carry's apex
        # knot (instead of on the straight line), e.g. lifted toward the body and then over a container's near wall
        self.mid_obj = mid_obj
        # seek (opt-in; None = unchanged): the reach ends seek["stop"] m short of the grasp along the approach, and a
        # servoed descent (seek["v"] m/s) brings the open hand onto the grasp: every seek["dt"] s the pinch centre is
        # measured (FK of the MEASURED joints, obs) against the target and the rest of the descent is shifted by
        # gain x the error across the approach (total <= seek["max"] m); at the end one full 3-D correction if the error
        # exceeds seek["tol"] m. Open-loop knots landed 12-19 mm off on a 26 mm block (pelvis tilt + 1-2 deg joint
        # errors on the leaning trunk; toys_in_lidded_bin): the thumb came down on the block's top.
        # seek["trunk"] (opt-in; absent / False = unchanged): True or a dict {settle_v deg/s 4, settle_max s 0.4,
        # tol m 0.01, n 1, T_min s 0.25, T_max s 0.6, bias 0, bias_max deg 6}: the reach end is closed on the MEASURED
        # trunk and root. Why: with the trunk in the reach knots the hand arrived 68-145 mm off in dev runs.
        # One cause is a trunk that stops short of its knot (set_place_setting near edge: the resting left forearm,
        # pinned between Spine1 and the lap at 65 N, held each trunk flexion ~2 deg short = ~70 mm at the hand), and the
        # old retarget re-solved the arm about the COMMANDED trunk, so it never saw that. The others are body contacts the
        # IK does not model (upper arm on the chest: keep_out_kw cross_body=True; the trunk leaning back into the chair;
        # the forearm on the table with table=False) and plan-IK misses. With it:
        #   1. (trunk=True) the seek-start knot is solved arm-only from the grasp knot, its trunk held at the grasp
        #      knot's (the separate seek chain could pick another branch: q_st arm-only at 69 mm, grasp knot leaned);
        #   2. gate at the reach end: hold until the trunk + arm joint speeds are < settle_v (at most settle_max s), then,
        #      if the pinch centre is > tol m off, re-solve the seek-start and grasp knots arm-only about the measured
        #      trunk / root (the trunk command stays at its knot) and move there in one min-jerk correction (T_min-T_max
        #      s, by distance); up to n corrections, then the descent;
        #   3. every retarget of the descent is solved the same way (measured trunk / root, trunk command held).
        # via (opt-in; None = unchanged): callable ctx -> world point (3,) the wrist passes on the way to the pre pose
        # (one more knot of the reach spline, no stop), e.g. over a container wall the hand must cross
        self.via = via
        self.tip = tip               # opt-in: thumb - index tip pinch (PinchShape tip=True, the other fingers tucked)
        self.seek = None if seek is None else {"stop": 0.03, "v": 0.05, "dt": 0.12, "gain": 0.6, "max": 0.03,
                                               "tol": 0.003, "f": 0.5, **seek}
        if self._th is not None and self.seek is not None:
            self.seek.setdefault("trunk", True)
        self.flip, self.pre, self.open_margin = flip, pre, open_margin
        self.grip_load, self.squeeze_max, self.squeeze_rate, self.k_grip, self.v_close = grip_load, squeeze_max, squeeze_rate, k_grip, v_close
        self.apex, self.hover, self.T_reach, self.T_carry, self.v_down = apex, hover, T_reach, T_carry, v_down
        self.retreat, self.servo, self.trunk, self.stiff_arm = retreat, servo, trunk, stiff_arm
        self.keep_out_kw = dict(keep_out_kw or {})
        # (opt-in): keep_out_kw["trunk"] = kin.trunk_keep_outs' parts (True | {"chair", "idle", "upper"}). With
        # {"idle": "relax"} (and trunk=True) every knot also carries the idle arm's joints, solved clear of the trunk,
        # lap and table and pulled to their posture at this skill's start (filled in at start() unless given).
        self._ko_kw0 = self.keep_out_kw
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.timeout_s = timeout_s
        self.t_expected_end = None

    # ---- plan-time IK ------------------------------------------------------------------------------------------------
    def _ik(self, ctx, pose: Pose, hand_q: dict, restart: bool):
        kin = ctx.kin
        ko = kin.default_keep_outs(ctx.scene, self.side, grasp=self.obj, **self.keep_out_kw)
        other = "L_" if self.side == "R" else "R_"
        relax = bool(self.trunk) and _idle_relax_cfg(self.keep_out_kw) is not None     # opt-in
        if relax:
            from hoigenbench.skills.kin import arm_joints
            idle_set = set(arm_joints(other[0]))
        if self.trunk:
            # trunk=True (the claw.py fix): kin.solve's trunk_mode "auto" returns only the joints it moved;
            # the rest stay at the private model's CURRENT values, which inside _chain are the previous knot's solution,
            # not the commanded ones (filling them with commanded values put knots up to 20 cm off). Every knot gets the
            # arm + trunk joints the solver held, at the values it held them. trunk=False: unchanged.
            names = [n for n in kin.actuator_names if (n.startswith(self.side + "_") and not _is_hand(n))
                     or n.split("_")[0] in ("Spine1", "Spine2", "Chest") or (relax and n in idle_set)]
            held = kin.get(names)
        sol = kin.solve(self.side, pose, trunk=self.trunk, keep_out=ko, hand_q=hand_q, iters=200, restarts=restart,
                        w_center=3e-3)
        q = {k: float(v) for k, v in sol.targets.items()
             if (not k.startswith(other) or (relax and k in idle_set)) and not _is_hand(k)}
        if self.trunk:
            q = {**held, **q}
        return sol, q

    # ---- trunk_hold ---------------------------------------------------------------------------------------------------
    def _hold_names(self, ctx):
        """(arm + trunk + idle names as _ik's knots carry them, trunk names, idle arm names)."""
        kin = ctx.kin
        from hoigenbench.skills.kin import arm_joints
        idle = set(arm_joints("L" if self.side == "R" else "R")) if _idle_relax_cfg(self.keep_out_kw) is not None else set()
        tr = [n for n in kin.actuator_names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        names = [n for n in kin.actuator_names if (n.startswith(self.side + "_") and not _is_hand(n)) or n in tr or n in idle]
        return names, tr, [n for n in names if n in idle]

    def _hold_plan(self, ctx, poses, hand_qs):
        """The six knots with the trunk HELD: one posture for the pick knots, one for the place knots (see __init__).
        Returns (knots, bad, err, hold) like _chain plus hold = {"pick", "place" (trunk + idle joints), "sol"}."""
        kin, th = ctx.kin, self._th
        names, tr, idle = self._hold_names(ctx)
        hn = tr + idle
        at = th.get("at", "both")
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        skw, sols, warm, full_q = dict(th.get("solve_kw") or {}), {}, None, {}

        def tsolve(which, P, hq, restart):
            nonlocal warm
            old = dict(kin.solve_defaults)
            kin.solve_defaults.update(skw)
            if th.get("lean_deg") is not None:
                # a GIVEN seated forward lean (seatlean.lean_targets' split over the three flex joints): the trunk
                # solve stays in a box about it (flex +- lean_tol_deg 2, rot +- lean_rot_deg 8, lat +- 1.5)
                from . import seatlean as SL
                ld = th["lean_deg"]
                ld = float(ld[0 if which == "pick" else 1] if isinstance(ld, (list, tuple)) else ld)
                home = ctx.blackboard.get("pp_trunk_home") or commanded(ctx, tr)
                lt = SL.lean_targets(ctx, ld, base={n: home[n] for n in tr if n in home})
                tol = {"flex": float(th.get("lean_tol_deg", 2.0)), "rot": float(th.get("lean_rot_deg", 8.0)), "lat": 1.5}
                kin.solve_defaults["trunk_bounds"] = {
                    n: (lt.get(n, home[n]) - math.radians(tol[n.split("_")[-1]]), lt.get(n, home[n]) + math.radians(tol[n.split("_")[-1]]))
                    for n in tr}
            try:
                sol, q = self._ik(ctx, P, hq, restart)
            finally:
                kin.solve_defaults.clear()
                kin.solve_defaults.update(old)
            sols[which] = (int(sol.ok), round(float(sol.pos_err_m) * 1e3, 1))
            warm = warm or q
            full_q[which] = q
            return {n: float(q[n]) for n in hn if n in q}

        tq = {k: ({n: float(v) for n, v in th[k].items()} if th.get(k) else None) for k in ("pick", "place")}
        Pg = poses[1]
        if th.get("os"):
            kin.mj.mj_kinematics(kin.m, kin.d)
            d = np.asarray(Pg.p, float) - np.asarray(kin.body_pose("RightShoulder" if self.side == "R" else "LeftShoulder").p, float)
            d[2] = 0.0
            Pg = Pose(np.asarray(Pg.p, float) + float(th["os"]) * d / (np.linalg.norm(d) + 1e-9), Pg.R)
        if tq["pick"] is None and at in ("both", "pick"):
            tq["pick"] = tsolve("pick", Pg, hand_qs[1], True)
        if tq["place"] is None and at in ("both", "place"):
            tq["place"] = tsolve("place", poses[4], hand_qs[4], True)
        tq["pick"] = tq["pick"] or tq["place"]
        tq["place"] = tq["place"] or tq["pick"]
        kin.sync(ctx.obs["mj_qpos"])
        start = commanded(ctx, names)
        full = lambda t: {**{n: start[n] for n in hn}, **t}
        tp, td = full(tq["pick"]), full(tq["place"])
        f = float(self.mid_frac)
        tm = {n: (1.0 - f) * tp[n] + f * td[n] for n in hn}
        # arm-only knots about the held trunk, each warm-started at its trunk solve's arm (grasp first, then pre and
        # mid from it; set-down first, then hover and retreat from it)
        out, bad, err = [None] * len(poses), 0, 0.0
        self._errs = [None] * len(poses)
        for i in (1, 0, 2, 4, 3, 5):
            P, hq = poses[i], hand_qs[i]
            w = full_q.get("pick" if i < 3 else "place") if i in (1, 4) else out[1 if i < 3 else 4]
            sol, q = self._arm_solve(ctx, P, hq, names, base={**start, **(w or out[1] or {}), **(tp if i < 2 else tm if i == 2 else td)},
                                     restart=(i == 1 and warm is None))
            self._errs[i] = (int(sol.ok), round(float(sol.pos_err_m) * 1e3, 1))
            out[i] = q
            bad += int(not sol.ok)
            err = max(err, float(sol.pos_err_m))
        return out, bad, err, {"pick": tp, "place": td, "sol": sols, "tr": tr, "idle": idle}

    def _hold_upright(self, ctx):
        """trunk_hold["upright"]: the knot after the retreat: the trunk back at its home posture, the wrist carried back
        with the shoulder (arm-only IK about the upright trunk), the idle arm back at its rest."""
        kin, th, h = ctx.kin, self._th, self._hold
        home = ctx.blackboard.get("pp_trunk_home", {})
        tgt = {**{n: home.get(n, self.q_start[n]) for n in h["tr"] + h["idle"]},
               **(th["upright"] if isinstance(th["upright"], dict) else {})}
        sh = "RightShoulder" if self.side == "R" else "LeftShoulder"

        def shoulder(q):
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kin.set_commanded(q)
            kin.mj.mj_kinematics(kin.m, kin.d)
            return np.asarray(kin.body_pose(sh).p, float).copy()
        q5 = self.qs[5]
        dsh = shoulder({**q5, **tgt}) - shoulder(q5)
        # the idle arm stays at its clear posture in the solve (it returns last, in the motion). The carried-back wrist
        # is raised until the keep-outs allow it (a dev run: straight back out of a drawer well the hand met the drawer's
        # front panel, 76 N; a deep well also needs a retreat that clears its rim)
        for lift in (0.0, 0.05, 0.10, 0.15):
            W = Pose(np.asarray(self.poses[5].p, float) + dsh + np.array([0.0, 0.0, lift]), self.poses[5].R)
            sol, q = self._arm_solve(ctx, W, self.q_open, self.names, base={**q5, **{n: tgt[n] for n in h["tr"]}})
            if sol.ok or float(sol.pos_err_m) < 0.010:
                break
        q = {**q, **{n: tgt[n] for n in h["idle"]}}
        lean = max([abs(q5[n] - tgt[n]) for n in h["tr"]] + [0.0])
        self.q_up, self.T_up = q, float(th.get("T_up") or max(1.0, math.degrees(lean) / 20.0))
        return sol

    def _hold_fix(self, ctx, key: str, tau: float, T: float, y, k: int, hand_q: dict):
        """trunk_hold["fix"]: in the last fix["T"] s of a movement ending at knot k, that knot re-solved once (arm-only,
        about the MEASURED trunk / root) and the difference blended in (min-jerk). The reach's fix is skipped with a
        seek (it ends at the seek start; the seek corrects)."""
        fx = self._fix
        if fx is None or (key == "r" and self.seek is not None):
            return y
        if key not in fx and tau >= T - fx["T"]:
            sol, qn = self._arm_solve(ctx, self.poses[k], hand_q, self.names)
            mx = math.radians(fx["max_deg"])
            d = np.clip(np.array([qn[n] - self.qs[k][n] for n in self.names]), -mx, mx)
            fx[key] = (tau, d)
            ctx.mark(skill=self.name, side=self.side, event="hold_fix", at=key, ik_mm=round(float(sol.pos_err_m) * 1e3, 1),
                     d_deg=round(math.degrees(float(np.abs(d).max())), 2))
        if key in fx:
            t0, d = fx[key]
            y = np.asarray(y, float) + d * _M.minjerk(float(np.clip((tau - t0) / fx["T"], 0.0, 1.0)))
        return y

    def _knot_mark(self, ctx, which: str, pose: Pose) -> None:
        """trunk_hold: the MEASURED wrist against a planned knot (event knot)."""
        kin, h = ctx.kin, self._hold
        kin.sync(ctx.obs["mj_qpos"])
        w = kin.wrist(self.side)
        e = np.asarray(w.p, float) - np.asarray(pose.p, float)
        ms, cm = kin.get(h["tr"]), commanded(ctx, h["tr"])
        lag = {n: round(math.degrees(cm[n] - ms[n]), 2) for n in h["tr"] if abs(cm[n] - ms[n]) > math.radians(0.3)}
        kin.set_commanded(ctx.cmd.targets)
        ec = np.asarray(kin.wrist(self.side).p, float) - np.asarray(pose.p, float)
        kin.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="knot", which=which,
                 err_mm=round(float(np.linalg.norm(e)) * 1e3, 1), e_mm=np.round(e * 1e3, 1).tolist(),
                 cmd_err_mm=round(float(np.linalg.norm(ec)) * 1e3, 1), trunk_lag_deg=lag)

    def _done(self, ctx) -> Status:
        if self.sync:                                # hand the arm back to the ArmDriver where it is commanded
            from hoigenbench.skills.pinch import sync_driver
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            w = kin.wrist(self.side)
            sync_driver(ctx, self.side, w.p, w.R)
            kin.sync(ctx.obs["mj_qpos"])
            try:
                from hoigenbench.skills.reach import ArmDriver
                drv = ArmDriver.of(ctx, self.side)
                drv.targets, drv.vel, drv.ik, drv.t_last = {}, {}, None, None
                drv._qs_prev, drv._vs, drv._acc = {}, {}, {}
            except Exception:
                pass
            ctx.mark(skill=self.name, side=self.side, event="driver_sync")
        return Status.DONE

    def _chain(self, ctx, poses, hand_qs):
        if self._th is not None and getattr(self, "qs", None) is not None:
            # trunk_hold: after the plan every re-solve is arm-only about the COMMANDED trunk / idle arm
            names = list(self.qs[0])
            prev, out, bad, err = commanded(ctx, names), [], 0, 0.0
            self._errs = []
            for P, hq in zip(poses, hand_qs):
                sol, prev = self._arm_solve(ctx, P, hq, names, base=prev)
                self._errs.append((int(sol.ok), round(float(sol.pos_err_m) * 1e3, 1)))
                out.append(prev)
                bad += int(not sol.ok)
                err = max(err, float(sol.pos_err_m))
            return out, bad, err
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        out, bad, err = [], 0, 0.0
        self._errs = []
        for i, (P, hq) in enumerate(zip(poses, hand_qs)):
            sol, q = self._ik(ctx, P, hq, restart=(i == 0))
            self._errs.append((int(sol.ok), round(float(sol.pos_err_m) * 1e3, 1)))
            out.append(q)
            bad += int(not sol.ok)
            err = max(err, float(sol.pos_err_m))
        kin.sync(ctx.obs["mj_qpos"])
        return out, bad, err

    def start(self, ctx) -> None:
        s = self.side
        self.qs = None
        holds = {}
        if getattr(self, "_fix", None) is not None:
            self._fix = {k: v for k, v in self._fix.items() if k not in ("r", "c")}
        ir = _idle_relax_cfg(self._ko_kw0)
        if ir is not None and ir.get("rest") is None:          # the idle arm's rest = its posture now
            from hoigenbench.skills.kin import arm_joints
            t = dict(self._ko_kw0["trunk"])
            t["idle"] = {**ir, "rest": commanded(ctx, arm_joints("L" if s == "R" else "R"))}
            self.keep_out_kw = {**self._ko_kw0, "trunk": t}
        if self.shape_arg is not None:
            self.shape = self.shape_arg(ctx) if callable(self.shape_arg) else self.shape_arg
        else:
            self.shape = PinchShape.of(ctx, s, tip=True) if self.tip else PinchShape.of(ctx, s)
        g = self.grasp(ctx)
        if self.tip:
            g = [{**c, "fingers": 1} for c in (g if isinstance(g, (list, tuple)) else [g])]
        o = ctx.scene.obj(self.obj)
        self.mass = float(ctx.info["constants"]["objects"][self.obj].get("mass", o.mass))
        p0, R0 = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
        G = self.goal(ctx)
        dR = np.asarray(G.R, float) @ R0.T
        up = np.array([0.0, 0.0, 1.0])
        best, tried = None, []
        cands = g if isinstance(g, (list, tuple)) else [g]
        for ci, sgn in [(ci, sg) for ci in range(len(cands)) for sg in ((1.0, -1.0) if self.flip else (1.0,))]:
            g = cands[ci]
            w = float(g["w"])
            Wg = _wrist_pose(self.shape, w, g["c"], sgn * np.asarray(g["u"], float), g["a"])
            a = np.asarray(g["a"], float) / np.linalg.norm(g["a"])
            Wpre = Pose(Wg.p - self.pre * a, Wg.R)
            move = lambda Wp, pg, Rg=dR: Pose(pg + Rg @ (Wp.p - p0), Rg @ Wp.R)     # the wrist when the object frame is at pg
            Wdown = move(Wg, np.asarray(G.p, float))
            Whov = Pose(Wdown.p + self.hover * up, Wdown.R)
            mid = Wg.p + self.mid_frac * (Whov.p - Wg.p)
            if self.mid_obj is not None:
                mid[:2] = Wg.p[:2] + (np.asarray(self.mid_obj(ctx), float)[:2] - p0[:2])
            mid[2] = max(Wg.p[2], Whov.p[2]) + self.apex * min(1.0, float(np.linalg.norm(Whov.p - Wg.p)) / 0.25)
            from hoigenbench.skills.motion import _exp, _rotvec
            Wmid = Pose(mid, _exp(0.5 * _rotvec(Whov.R @ Wg.R.T)) @ Wg.R)
            Wret = Pose(Wdown.p + self.retreat * (up - 0.3 * (Wdown.R @ self.shape.frame(w)[1])), Wdown.R)
            poses = [Wpre, Wg, Wmid, Whov, Wdown, Wret]
            nf = int(g.get("fingers", 4))
            qo, qg = self.shape.q(w + self.open_margin, nf), self.shape.q(w + 0.004, nf)
            hq = [qo, qg, qg, qg, qg, qo]
            if self._th is not None:
                qs, bad, err, holds[(ci, sgn)] = self._hold_plan(ctx, poses, hq)
            else:
                qs, bad, err = self._chain(ctx, poses, hq)
            key = (bad, round(err, 3))
            tried.append((ci, sgn, bad, round(err * 1e3, 1), self._errs))
            if best is None or key < best[0]:
                best = (key, sgn, qs, poses, ci)
            if bad == 0:
                break
        (bad, err), sgn, qs, poses, ci = best
        g = cands[ci]
        w = self.w = float(g["w"])
        nf = self.nf = int(g.get("fingers", 4))
        self.q_open, self.q_grip = self.shape.q(w + self.open_margin, nf), self.shape.q(w + 0.004, nf)
        self.qs, self.poses, self.p0, self.R0, self.G, self.dR = qs, poses, p0, R0, G, dR
        self.g_sel = {"c": np.asarray(g["c"], float), "u": sgn * np.asarray(g["u"], float), "a": np.asarray(g["a"], float)}
        if self.seek is not None:
            a = np.asarray(g["a"], float) / np.linalg.norm(g["a"])
            Wst = Pose(poses[1].p - self.seek["stop"] * a, poses[1].R)
            if (self.seek.get("trunk") or self._th is not None) and self.trunk:
                # seek["trunk"]: from the grasp knot, arm only, its trunk held (same branch as the grasp knot)
                ssol, q_st = self._arm_solve(ctx, Wst, self.q_open, list(qs[0]), base=qs[1])
                sbad, serr = int(not ssol.ok), float(ssol.pos_err_m)
            else:
                (_, q_st, q_g2), sbad, serr = self._chain(ctx, [poses[0], Wst, poses[1]], [self.q_open, self.q_open, self.q_grip])
            self.q_st, self.W_st = q_st, Wst
            ctx.mark(skill=self.name, event="seek_plan", ik_bad=sbad, err_mm=round(serr * 1e3, 1))
        names = list(qs[0])
        self.names = names
        self.q_start = commanded(ctx, names)
        self.h_start = commanded(ctx, list(self.q_open))
        if self._th is not None:
            h = self._hold = holds[(ci, sgn)]
            ctx.blackboard.setdefault("pp_trunk_home", {n: self.q_start[n] for n in h["tr"] + h["idle"]})
            usol = self._hold_upright(ctx) if self._th.get("upright") else None
            dg = lambda t: {n: round(math.degrees(t[n]), 1) for n in h["tr"] if abs(t[n] - self.q_start[n]) > 1e-3}
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="trunk_hold", pick_deg=dg(h["pick"]), place_deg=dg(h["place"]),
                     trunk_sol=h["sol"], knots=self._errs if len(tried) == 1 else tried[[x[:2] for x in tried].index((ci, sgn))][4],
                     idle_deg=round(math.degrees(max([abs(h["pick"][n] - self.q_start[n]) for n in h["idle"]] + [0.0])), 1),
                     upright=None if usol is None else (int(usol.ok), round(float(usol.pos_err_m) * 1e3, 1)))
        dist = float(np.linalg.norm(poses[0].p - ctx.kin.wrist(s).p))
        self.Tr = self.T_reach or max(1.0, _M.reach_duration(dist))
        dcar = float(np.linalg.norm(poses[2].p - poses[1].p) + np.linalg.norm(poses[3].p - poses[2].p))
        self.Tc = self.T_carry or max(1.4, 1.0 + 2.2 * dcar)
        self.phase, self.t0, self.sq = "reach", ctx.t, 0.0
        self.t_expected_end = ctx.t + self.Tr + 0.6 + self.Tc + 1.5
        # a hand resting on the lap is under the table top: come up behind the table's near edge first (one more knot
        # of the same spline, no stop), as the library's Reach does
        from hoigenbench.skills.motion import _exp, _rotvec
        from hoigenbench.skills.reach import Reach
        W0 = ctx.kin.wrist(s)
        tz = float(ctx.scene.table_z)
        knots, timing, tcur = [self.q_start], [], 0.0
        if self.via is not None:
            # one or more via points; the first turns the hand halfway to the pre pose's attitude, the later ones hold it
            pts = np.asarray(self.via(ctx), float).reshape(-1, 3)
            Ws = [Pose(pv, (_exp(0.5 * _rotvec(poses[0].R @ W0.R.T)) @ W0.R) if (k == 0 and len(pts) == 1)
                       else (_exp((k + 1) / len(pts) * _rotvec(poses[0].R @ W0.R.T)) @ W0.R)) for k, pv in enumerate(pts)]
            qvs, vbad, verr = self._chain(ctx, Ws, [self.q_open] * len(Ws))
            prev = W0.p
            for pv, qv in zip(pts, qvs):
                T1 = 0.5 + 1.5 * float(np.linalg.norm(pv - prev))
                knots.append(qv)
                timing.append((tcur, T1))
                tcur += 0.65 * T1
                prev = pv
            d2 = float(np.linalg.norm(poses[0].p - pts[-1]))
            ctx.mark(skill=self.name, event="via", p=np.round(pts, 3).tolist(), ok=not vbad, err_mm=round(verr * 1e3, 1))
        elif W0.p[2] < tz + 0.03:
            edge = float(Reach._edge_y(ctx))
            pv = np.array([W0.p[0] + 0.35 * (poses[0].p[0] - W0.p[0]), min(W0.p[1], edge - 0.12),
                           max(tz + 0.11, poses[0].p[2] - 0.01)])
            Wv = Pose(pv, _exp(0.5 * _rotvec(poses[0].R @ W0.R.T)) @ W0.R)
            (qv,), vbad, verr = self._chain(ctx, [Wv], [self.q_open])
            d1, d2 = float(np.linalg.norm(pv - W0.p)), float(np.linalg.norm(poses[0].p - pv))
            T1 = 0.5 + 1.5 * d1
            knots.append(qv)
            timing.append((0.0, T1))
            tcur = 0.65 * T1
            ctx.mark(skill=self.name, event="via", p=np.round(pv, 3).tolist(), ok=not vbad, err_mm=round(verr * 1e3, 1))
        else:
            d2 = dist
        T2 = (0.6 + 1.5 * d2) if self.T_reach is None else self.T_reach
        via_end = max([a_ + b_ for a_, b_ in timing], default=0.0)
        timing += [(tcur, T2), (tcur + 0.93 * T2, 0.6)]
        self._spl_reach = self._spline(knots + [qs[0], self.q_st if self.seek is not None else qs[1]], timing)
        self.Tr = self._spl_reach.T
        self.t_expected_end = ctx.t + self.Tr + 0.6 + self.Tc + 1.5
        self._spl_carry = None
        if self._th is not None:
            # the reach's own laws for the idle arm (first) and the trunk (after `lead`, done at the pre knot's time)
            h, th = self._hold, self._th
            Tpre = tcur + T2
            Ti = float(th.get("T_idle", min(0.8, 0.5 * Tpre)))
            # a hand coming up from under the table first (via knot): the lean waits until it is out (hair_dryer:
            # leaning first drove the forearm into the table's underside, 85-120 N; with the lean from 0.8 x the
            # via's hand-over: RightForeArm-Spine1 80 N)
            ld = float(th.get("lead", max(0.5 * Ti, via_end)))
            self._hold_reach = {"Ti": Ti, "lead": min(ld, 0.6 * Tpre), "Tpre": Tpre,
                                "ii": [names.index(n) for n in h["idle"]], "ti": [names.index(n) for n in h["tr"]]}
            self.t_expected_end += self.T_up if self._th.get("upright") else 0.0
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="plan", flip=sgn, ik_bad=bad, ik_err_mm=round(err * 1e3, 1),
                 w=round(w, 4), T_reach=round(self.Tr, 2), T_carry=round(self.Tc, 2), cand=ci, tried=tried)

    def _pinch_err(self, ctx, u: float, rot: bool = False):
        """Target pinch centre (at descent progress u) minus the MEASURED one (world, m); rot=True also returns the
        rotation (rotvec, world) from the measured wrist attitude to the planned one."""
        from hoigenbench.skills.motion import _rotvec
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        W = kin.wrist(self.side)
        cl = self.shape.frame(self.w)[0]
        kin.sync(ctx.obs["mj_qpos"])
        a = self.g_sel["a"] / np.linalg.norm(self.g_sel["a"])
        c_t = self.g_sel["c"] - (1.0 - u) * self.seek["stop"] * a
        e = c_t - (np.asarray(W.p, float) + np.asarray(W.R, float) @ cl)
        if not rot:
            return e
        return e, np.asarray(_rotvec(np.asarray(self.poses[1].R, float) @ np.asarray(W.R, float).T), float)

    def _arm_solve(self, ctx, pose: Pose, hand_q: dict, names: list, base: dict | None = None, tbias: dict | None = None,
                   restart: bool = False):
        """seek["trunk"]: arm-only IK of `pose` with the trunk and root where they are. base = a knot (plan time):
        the model at the commanded posture with that knot over it, the result keeps the knot's trunk; base None (seek
        time): the MEASURED trunk / root / legs with the commanded arm as the warm start, the result keeps the COMMANDED
        trunk (the arm absorbs the trunk's shortfall); tbias {trunk joint: rad} is added to both (the trunk command
        raised by the measured shortfall, seek["trunk"]["bias"], and the trunk expected to follow it). Returns (sol, q)
        over `names`."""
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        if base is None:
            kin.set_commanded(ctx.cmd.targets, skip=("Spine1", "Spine2", "Chest"))
            held = commanded(ctx, names)
            if tbias:
                kin.set_commanded({n: kin.get([n])[n] + v for n, v in tbias.items()})
                held.update({n: held[n] + v for n, v in tbias.items() if n in held})
        else:
            kin.set_commanded(ctx.cmd.targets)
            kin.set_commanded(base)
            held = {n: float(base[n]) for n in names}
        ko = kin.default_keep_outs(ctx.scene, self.side, grasp=self.obj, **self.keep_out_kw)
        other = "L_" if self.side == "R" else "R_"
        sol = kin.solve(self.side, pose, trunk=False, keep_out=ko, hand_q=hand_q, iters=200, restarts=restart,
                        w_center=3e-3)
        q = {**held, **{k: float(v) for k, v in sol.targets.items()
                        if k in held and not k.startswith(other) and not _is_hand(k)}}
        kin.sync(ctx.obs["mj_qpos"])
        return sol, q

    def _seek_gate(self, ctx) -> bool:
        """seek["trunk"]: settle + correction at the reach end (see __init__); True while it drives the arm."""
        g = getattr(self, "_gate", None)
        if g is not None and g["mode"] == "done":
            return False
        tk = self.seek["trunk"] if isinstance(self.seek["trunk"], dict) else {}
        t, kin = ctx.t, ctx.kin
        if g is None:
            g = self._gate = {"mode": "settle", "t": t, "t0": t, "n": 0, "e": [], "wait": 0.0, "y1": None,
                              "y": np.array([self.q_st[n] for n in self.names])}
        if g["mode"] == "corr":
            u = _M.minjerk(min(1.0, (t - g["t"]) / g["T"]))
            self._arm(ctx, g["ya"] + u * (g["yb"] - g["ya"]))
            write(ctx, self.q_open)
            if u >= 1.0:
                g["y"], g["t"] = g["yb"], t
                g["mode"] = "settle" if g["n"] < int(tk.get("n", 1)) else "end"
            if g["mode"] != "end":
                return True
        if g["mode"] == "settle":
            self._arm(ctx, g["y"])
            write(ctx, self.q_open)
            dof = [int(kin.m.jnt_dofadr[kin.m.joint(n).id]) for n in self.names
                   if n.split("_")[0] in ("Spine1", "Spine2", "Chest") or (n.startswith(self.side + "_") and n.split("_", 1)[1] in
                                                                         ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot",
                                                                          "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev"))]
            vmax = float(np.max(np.abs(np.asarray(ctx.obs["mj_qvel"], float)[dof]))) if dof else 0.0
            if vmax > math.radians(float(tk.get("settle_v", 4.0))) and t - g["t"] < float(tk.get("settle_max", 0.4)):
                return True
            g["wait"] += t - g["t"]
            e = self._pinch_err(ctx, 0.0)
            g["e"].append(np.round(e * 1e3, 1).tolist())
            if float(np.linalg.norm(e)) > float(tk.get("tol", 0.01)) and g["n"] < int(tk.get("n", 1)):
                tb = None
                if float(tk.get("bias", 0.0)) > 0 and g["n"] == 0:
                    # bias (opt-in gain): the trunk command raised by gain x its measured shortfall (<= bias_max deg),
                    # once, at the first correction; the arm is solved about the trunk expected to follow
                    kin.sync(ctx.obs["mj_qpos"])
                    tn = [n for n in self.names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
                    cm, ms, bm = commanded(ctx, tn), kin.get(tn), math.radians(float(tk.get("bias_max", 6.0)))
                    tb = {n: float(np.clip(float(tk["bias"]) * (cm[n] - ms[n]), -bm, bm)) for n in tn}
                    g["bias_deg"] = {n: round(math.degrees(v), 1) for n, v in tb.items() if abs(v) > 1e-3}
                s0, q0 = self._arm_solve(ctx, self.W_st, self.q_open, self.names, tbias=tb)
                s1, q1 = self._arm_solve(ctx, self.poses[1], self.q_open, self.names, tbias=tb)
                yb = np.array([q0[n] for n in self.names])
                g.update(mode="corr", t=t, ya=g["y"].copy(), yb=yb, y1=q1, n=g["n"] + 1,
                         T=float(np.clip(0.25 + 4.0 * float(np.linalg.norm(e)), tk.get("T_min", 0.25), tk.get("T_max", 0.6))))
                g.setdefault("ik", []).append((round(float(s0.pos_err_m) * 1e3, 1), round(float(s1.pos_err_m) * 1e3, 1)))
                return True
            g["mode"] = "end"
        # end: the descent starts from the corrected seek-start posture toward the re-solved grasp knot
        g["mode"] = "done"
        self.q_st = {n: float(v) for n, v in zip(self.names, g["y"])}
        if g["y1"] is not None:
            self.qs = list(self.qs)
            self.qs[1] = dict(g["y1"])
        ctx.mark(skill=self.name, event="seek_gate", e_mm=g["e"], n=g["n"], wait_s=round(g["wait"], 2),
                 ik_mm=g.get("ik", []), dt=round(t - g["t0"], 2), bias_deg=g.get("bias_deg"))
        return False

    def _seek(self, ctx) -> None:
        """The servoed final descent (see `seek` in __init__); then phase "close" from the corrected posture."""
        t, sk = ctx.t, self.seek
        self.t_expected_end = max(self.t_expected_end or 0.0, t + 1.0 + self.Tc + 1.5)
        if sk.get("trunk") and self._seek_gate(ctx):
            return
        cs = getattr(self, "_seek_st", None)
        if cs is None:
            y0 = np.array([self.q_st[n] for n in self.names])
            y1 = np.array([self.qs[1][n] for n in self.names])
            cs = self._seek_st = {"t0": t, "u": 0.0, "s": 0.0, "y0": y0, "y1": y1, "shift": np.zeros(3), "t_srv": -1.0,
                                  "L": sk["stop"], "n": 0, "fin": None, "e0": None, "rot": np.zeros(3), "r0": None}
        a = self.g_sel["a"] / np.linalg.norm(self.g_sel["a"])

        def retarget(shift):
            # the wrist turned by the attitude correction cs["rot"] ABOUT the pinch centre, then shifted
            from hoigenbench.skills.motion import _exp
            Wg = self.poses[1]
            cl = self.shape.frame(self.w)[0]
            Rn = _exp(cs["rot"]) @ np.asarray(Wg.R, float)
            cg = np.asarray(Wg.p, float) + np.asarray(Wg.R, float) @ cl
            if sk.get("trunk"):          # about the measured trunk / root, the trunk command held
                _, qn = self._arm_solve(ctx, Pose(cg + shift - Rn @ cl, Rn), self.q_open, self.names)
            else:
                (qn,), _, _ = self._chain(ctx, [Pose(cg + shift - Rn @ cl, Rn)], [self.q_open])
            ycur = cs["y0"] + cs["u"] * (cs["y1"] - cs["y0"])
            cs["y0"], cs["y1"], cs["u"] = ycur, np.array([qn[n] for n in self.names]), 0.0
            cs["n"] += 1

        if cs["fin"] is None:
            if t - cs["t_srv"] >= sk["dt"] and cs["s"] < 0.85:
                e, rv = self._pinch_err(ctx, cs["s"], rot=True)
                if cs["e0"] is None:
                    cs["e0"], cs["r0"] = np.round(e * 1e3, 1).tolist(), np.round(np.degrees(rv), 1).tolist()
                ep = e - (e @ a) * a                          # across the approach only (along it, the arm's lag)
                if sk.get("rot", 0.0) > 0 and float(np.linalg.norm(rv)) > math.radians(2.0):
                    # attitude servo (opt-in seek["rot"] = max total deg): blocks2's hand came down turned 20 deg about
                    # the vertical and pinched the block across a corner (thumb on the front face)
                    r_ = cs["rot"] + sk["gain"] * rv
                    mr = math.radians(sk["rot"])
                    nr = float(np.linalg.norm(r_))
                    cs["rot"] = r_ if nr <= mr else r_ * (mr / nr)
                    if float(np.linalg.norm(ep)) <= 0.002:
                        retarget(cs["shift"])
                        cs["L"] = (1.0 - cs["s"]) * sk["stop"]
                if float(np.linalg.norm(ep)) > 0.002:
                    sh = cs["shift"] + sk["gain"] * ep
                    n_ = float(np.linalg.norm(sh))
                    cs["shift"] = sh if n_ <= sk["max"] else sh * (sk["max"] / n_)
                    retarget(cs["shift"])
                    cs["L"] = (1.0 - cs["s"]) * sk["stop"]
                cs["t_srv"] = t
            ramp = _M.minjerk(min(1.0, (t - cs["t0"]) / 0.2))
            du = ramp * sk["v"] * ctx.dt
            cs["s"] = min(1.0, cs["s"] + du / sk["stop"])
            cs["u"] = min(1.0, cs["u"] + du / max(cs["L"], 1e-4))
            if cs["u"] >= 1.0 or self._F(ctx) >= sk["f"]:
                e, rv = self._pinch_err(ctx, 1.0, rot=True)
                cs["fin"] = t
                rbig = sk.get("rot", 0.0) > 0 and float(np.linalg.norm(rv)) > math.radians(2.0)
                if (float(np.linalg.norm(e)) > sk["tol"] or rbig) and self._F(ctx) < sk["f"]:
                    if rbig:
                        r_ = cs["rot"] + rv
                        mr = math.radians(sk["rot"])
                        nr = float(np.linalg.norm(r_))
                        cs["rot"] = r_ if nr <= mr else r_ * (mr / nr)
                    sh = cs["shift"] + e
                    n_ = float(np.linalg.norm(sh))
                    cs["shift"] = sh if n_ <= sk["max"] else sh * (sk["max"] / n_)
                    retarget(cs["shift"])
                    cs["fin_T"] = 0.3
                else:
                    cs["u"], cs["fin_T"] = 1.0, 0.0
                ctx.mark(skill=self.name, event="seek", e0_mm=cs["e0"], e_end_mm=np.round(e * 1e3, 1).tolist(),
                         r0_deg=cs["r0"], rot_deg=np.round(np.degrees(cs["rot"]), 1).tolist(),
                         shift_mm=np.round(cs["shift"] * 1e3, 1).tolist(), n=cs["n"], F=round(self._F(ctx), 2),
                         dt=round(t - cs["t0"], 2))
        else:
            cs["u"] = 1.0 if cs["fin_T"] <= 0 else _M.minjerk(min(1.0, (t - cs["fin"]) / cs["fin_T"]))
        y = cs["y0"] + cs["u"] * (cs["y1"] - cs["y0"])
        self._arm(ctx, y)
        write(ctx, self.q_open)
        if cs["fin"] is not None and t - cs["fin"] >= cs["fin_T"]:
            if cs["fin_T"] > 0:
                ef, rf = self._pinch_err(ctx, 1.0, rot=True)
                ctx.mark(skill=self.name, event="seek_fin", e_mm=np.round(ef * 1e3, 1).tolist(),
                         r_deg=np.round(np.degrees(rf), 1).tolist())
            yc = y.copy()
            f = lambda tau, yc=yc: yc
            f.T = self.Tr
            self._spl_reach = f                       # the close holds the corrected posture
            self.qs = list(self.qs)
            self.qs[1] = {n: float(v) for n, v in zip(self.names, yc)}     # the carry starts from it (no jump)
            self.phase, self.t0 = "close", t

    def _spline(self, knots, timing):
        """Overlapped minimum-jerk segments through joint knots (no overshoot, no stop at an inner knot):
        timing = [(t_start, T)] per segment; returns f(tau) -> joint vector, with f.T = the end time."""
        Y = np.array([[k[n] for n in self.names] for k in knots])
        D = np.diff(Y, axis=0)

        def f(tau, Y=Y, D=D, timing=list(timing)):
            y = Y[0].copy()
            for d, (t0, T) in zip(D, timing):
                y = y + d * _M.minjerk(float(np.clip((tau - t0) / T, 0.0, 1.0)))
            return y
        f.T = max(t0 + T for t0, T in timing)
        return f

    def _carry_corr(self, ctx, tau: float, y):
        cs = self.carry_servo
        st = self.__dict__.setdefault("_cst", {"i": 0, "t": 0.0, "a": np.zeros(len(self.names)),
                                               "b": np.zeros(len(self.names)), "q0": dict(self.q_hov),
                                               "d0": dict(self.q_down)})
        u = _M.minjerk(float(np.clip((tau - st["t"]) / max(self.Tc - st["t"], 0.3), 0.0, 1.0)))
        cur = st["a"] + u * (st["b"] - st["a"])
        if st["i"] < len(cs["at"]) and tau >= cs["at"][st["i"]] * self.Tc and self._F(ctx) > 0.3:
            st["i"] += 1
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            Wc = kin.wrist(self.side)
            Wh, Wd = self.poses[3], self.poses[4]
            loc = np.asarray(Wh.R, float).T @ (np.asarray(self.G.p, float) + np.array([0, 0, self.hover]) - np.asarray(Wh.p, float))
            e = (np.asarray(Wc.p, float) + np.asarray(Wc.R, float) @ loc) - np.asarray(ctx.scene.obj(self.obj).pos, float)
            e = cs["gain"] * e
            n = float(np.linalg.norm(e))
            e = e if n <= cs["max"] else e * (cs["max"] / n)
            c2, _, _ = self._chain(ctx, [Pose(Wh.p + e, Wh.R), Pose(Wd.p + e, Wd.R)], [self.q_grip, self.q_grip])
            st["a"], st["t"] = cur, tau
            st["b"] = np.array([c2[0][k] - st["q0"][k] for k in self.names])
            self.q_hov, self.q_down = c2[0], c2[1]
            ctx.mark(skill=self.name, event="carry_servo", err_mm=np.round(e * 1e3, 1).tolist(), frac=round(tau / self.Tc, 2))
        return np.asarray(y, float) + cur

    def _trim(self, ctx, q: dict) -> dict:
        tt = self.trunk_trim
        ki, mx, vg = float(tt.get("ki", 3.0)), math.radians(tt.get("max_deg", 5.0)), math.radians(tt.get("v_gate", 6.0))
        tn = [n for n in q if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        if not hasattr(self, "_tb"):
            self._tb, self._ty = {n: 0.0 for n in tn}, {n: q[n] for n in tn}
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        ms = kin.get(tn)
        frozen = self.phase in tt.get("freeze", ("close", "open"))
        for n in tn:
            v = (q[n] - self._ty.get(n, q[n])) / ctx.dt
            self._ty[n] = q[n]
            if not frozen and abs(v) < vg and n in ms:
                self._tb[n] = float(np.clip(self._tb.get(n, 0.0) + ki * (q[n] - ms[n]) * ctx.dt, -mx, mx))
            q[n] = q[n] + self._tb.get(n, 0.0)
        return q

    def _arm(self, ctx, y) -> None:
        q = {n: float(v) for n, v in zip(self.names, y)}
        if self.trunk_trim and self.trunk:
            q = self._trim(ctx, q)
        if os.environ.get("S8O_DBG") and self.trunk and ctx.t - getattr(self, "_dbg_t", -1.0) >= 0.5:   # dev log only
            self._dbg_t = ctx.t
            tn = [n for n in q if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
            ctx.kin.sync(ctx.obs["mj_qpos"])
            ms = ctx.kin.get(tn)
            ctx.mark(event="trk", phase=self.phase, d=" ".join(f"{n[0]}{n[5 if n[0]=='S' else 4]}{n.split('_')[1][:2]}:{math.degrees(q[n]):.1f}/{math.degrees(ms[n]):.1f}" for n in tn))
        write(ctx, q)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)

    def _F(self, ctx) -> float:
        return float(sum(hand_forces(ctx, self.side, self.obj).values()))

    def _grip(self, ctx) -> None:
        """Hold: a force loop on the commanded pad aperture self.ap: it closes while the summed pad force is under
        grip_load x weight and opens when over (gain k_grip m / (N s), rate-limited). The pads are ~6 mm thick, so first
        contact comes at a commanded aperture of about w + 12 mm (measured on the juice box: ~1.7 N per mm after)."""
        if self.pad_grip is not None:
            self._pg_step(ctx)
            return
        if self.hold is not None:
            self._hold_step(ctx)
            return
        F, tgt = self._F(ctx), self.grip_load * self.mass * 9.81
        d = float(np.clip(self.k_grip * (tgt - F), -self.squeeze_rate, self.squeeze_rate)) * ctx.dt
        if self.seek is not None and not self.seek.get("grip_open", False):
            # seek: the loop only tightens (people do not loosen a held object while moving it): the lift's force
            # spike (7 N on a 4.2 N target) opened the pads and the block slid out (block_a12)
            d = max(d, 0.0)
        self.ap = float(np.clip(self.ap - d, max(self.w - self.squeeze_max, 0.004), self.w + self.open_margin))
        self.sq = self.w - self.ap
        write(ctx, self.shape.q(self.ap, self.nf))
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)

    def _pg_step(self, ctx) -> None:
        """pad_grip: the hold by PadForceGrip (created at the first touch, from the aperture commanded then)."""
        if getattr(self, "_pg", None) is None:
            from hoigenbench.skills.padgrip import PadForceGrip
            kw = {"mass_kg": self.mass, "fingers": self.nf, "squeeze_max": self.squeeze_max + max(self.ap - self.w, 0.0),
                  "name": self.name, **self.pad_grip}
            self._pg = PadForceGrip(self.side, self.obj, self.shape, **kw)
            self._pg.reset(ctx, self.ap)
        self._pg.apply(ctx)
        if self._pg.stiff is None:
            ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        self.sq = self._pg.s

    def _pg_closed(self, ctx) -> bool:
        g = self._pg.last
        ok = min(g["thumb"], g["fingers"]) >= 0.8 * g["N"]
        self._ok_t = (getattr(self, "_ok_t", None) or ctx.t) if ok else None
        return self._ok_t is not None and ctx.t - self._ok_t >= 0.15


    # -- hold: a measured minimum pad force through the whole carry -------------------------------------------------
    # Why (utensils_in_drawer dev runs): the summed-force loop above was pinned at its aperture
    # floor (max(w - squeeze_max, 4 mm) on a 3 mm handle) from the carry's first 0.1 s, asking for 11.7 N and getting
    # 6-8 N, falling to 6.2 N as the wrist turned; the finger targets never moved (thumb-index link distance 57.0 ->
    # 56.8 mm) and the efforts were not the limit (all at 1.0: same loss, same instant). Its target, grip_load x
    # weight, ignores the MOMENT: a fork pinched 73 mm from its COM loads the pinch with up to 24 mNm once it turns
    # horizontal (15-18 mNm about the pinch axis at the loss, borne by friction on pads 9 mm apart).
    # What actually lets go (the hold on, 6.5-7 N per side: the same loss at the same wrist position): the finger
    # row is ~47 deg to the handle's axis and the index / middle pads are 25 mm apart, so on the 13 mm wide handle the
    # index pad sits on one EDGE (contact y -6.5 of +-6.5 mm) and the middle pad on the other. In the carry the index
    # pad rolls round its edge (contact normal 9 -> 20 -> 50 -> 76 -> 90 deg off the face in 0.4 s), stops opposing the
    # thumb, and thumb + middle are a pivot: the fork swings out. The cure is in the grasp (finger row along the
    # handle, or the utensil kept hanging until it is over the tray), not in the force.
    def _hold_sides(self, ctx):
        hf = hand_forces(ctx, self.side, self.obj)
        th = float(sum(v for k, v in hf.items() if "Thumb" in k))
        return th, float(sum(hf.values())) - th

    def _hold_q(self, ctx, ap: float) -> dict:
        """The shape at aperture ap; below the shape's smallest aperture the joints continue along the table's last
        closing direction (a squeeze: targets past contact, the pads press), clipped to the actuator ranges."""
        sh = self.shape
        wr, xs = getattr(sh, "w_real", None), getattr(sh, "xs", None)
        if wr is None or xs is None or ap >= wr[0] or not hasattr(sh, "_q"):
            return sh.q(ap, self.nf)
        x = xs[0] + (xs[0] - xs[1]) / max(float(wr[1] - wr[0]), 1e-6) * float(wr[0] - ap)
        q, k = sh._q(x, self.nf), ctx.kin
        for n in q:
            i = k.index.get(n)
            if i is not None and np.isfinite(k.alo[i]) and np.isfinite(k.ahi[i]):
                q[n] = float(np.clip(q[n], k.alo[i], k.ahi[i]))
        return q

    def _hold_wrist(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        return k.wrist(self.side)

    def _hold_init(self, ctx) -> None:
        h = self.hold
        o = ctx.scene.obj(self.obj)
        com = h.get("com")
        if com is None:                                    # the object's COM in its frame, from the kinematic copy
            com = (0.0, 0.0, 0.0)
            try:
                k = ctx.kin
                b = k.mj.mj_name2id(k.m, k.mj.mjtObj.mjOBJ_BODY, self.obj)
                if b >= 0:
                    com = np.array(k.m.body_ipos[b], float)
            except Exception:
                pass
        wr = getattr(self.shape, "w_real", None)
        floor = (float(wr[0]) if wr is not None else max(self.w - self.squeeze_max, 0.004)) - float(h["deep"])
        c = np.asarray(self.shape.frame(self.w + 0.004)[0], float) if hasattr(self.shape, "frame") else np.zeros(3)
        self._hs = {"com": np.asarray(com, float), "floor": floor, "c": c, "s": 1.0, "rfx_t": -1.0, "rfx_n": 0,
                    "hist": [], "Nmin": [np.inf, np.inf], "Nmax": 0.0, "slow_s": 0.0, "prof": None, "spl": None,
                    "ap_min": self.ap, "ref": None, "need": 0.0, "Nt": 0.0, "n": 0, "sum": 0.0, "short_s": 0.0}

    def _hold_rel(self, ctx):
        """(measured wrist, the object's COM in the wrist frame, the object's rotation in the wrist frame)."""
        st, o = self._hs, ctx.scene.obj(self.obj)
        W = self._hold_wrist(ctx)
        Rw, Ro = np.asarray(W.R, float), np.asarray(o.R, float)
        com = np.asarray(o.pos, float) + Ro @ st["com"]
        return W, Rw.T @ (com - np.asarray(W.p, float)), Rw.T @ Ro

    def _hold_load(self, r, acc) -> float:
        """Normal force per side that friction needs for the load at lever r (m, pinch -> COM): the larger of the
        shear share and the moment over the pads' spread."""
        h = self.hold
        f = self.mass * (np.array([0.0, 0.0, 9.81]) + np.asarray(acc, float))
        return float(max(np.linalg.norm(f) / (2.0 * h["mu"]), np.linalg.norm(np.cross(r, f)) / (h["mu"] * h["spread"])))

    def _hold_profile(self, ctx, cW) -> None:
        """The need along the carry spline (the object rigid in the hand): FK of the knots' joints, the COM's planned
        acceleration by differences. Rebuilt when a subclass swaps the spline."""
        st, k = self._hs, ctx.kin
        n = 61
        taus = np.linspace(0.0, self.Tc, n)
        P, Rm = [], []
        for tau in taus:
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded({nm: float(v) for nm, v in zip(self.names, self._spl_carry(tau))})
            k.mj.mj_kinematics(k.m, k.d)
            W = k.wrist(self.side)
            P.append(np.asarray(W.p, float) + np.asarray(W.R, float) @ cW)
            Rm.append(np.asarray(W.R, float))
        k.sync(ctx.obs["mj_qpos"])
        P = np.array(P)
        acc = np.gradient(np.gradient(P, taus, axis=0), taus, axis=0)
        need = np.array([self._hold_load(R @ (cW - st["c"]), a) for R, a in zip(Rm, acc)])
        st["prof"], st["spl"] = (taus, need), self._spl_carry
        v = np.linalg.norm(np.gradient(P, taus, axis=0), axis=1)
        i = int(np.argmax(need))
        h = self.hold
        ctx.mark(skill=self.name, event="hold_plan", need_max_N=round(float(need[i]), 2), at_s=round(float(taus[i]), 2),
                 need_start_N=round(float(need[0]), 2), need_end_N=round(float(need[-1]), 2),
                 target_max_N=round(float(np.clip(h["margin"] * need[i], h["N_min"], h["N_max"])), 2),
                 lever_mm=round(1e3 * float(np.linalg.norm(cW - st["c"])), 1), acc_max=round(float(np.linalg.norm(acc, axis=1).max()), 2),
                 v_max=round(float(v.max()), 2), capped=bool(h["margin"] * need[i] > h["N_max"]))

    def _hold_step(self, ctx) -> None:
        h = self.hold
        if getattr(self, "_hs", None) is None:
            self._hold_init(ctx)
        st, t = self._hs, ctx.t
        Nt, Nf = self._hold_sides(ctx)
        W, cW, Rrel = self._hold_rel(ctx)
        Rw = np.asarray(W.R, float)
        need = self._hold_load(Rw @ (cW - st["c"]), np.zeros(3))                  # the measured pose, static
        if self.phase == "carry":
            if st["spl"] is not self._spl_carry:
                self._hold_profile(ctx, cW)
            taus, prof = st["prof"]
            tau = t - self.t0
            sel = (taus >= tau - 1e-9) & (taus <= tau + h["look"])
            need = max(need, float(prof[sel].max()) if sel.any() else float(prof[-1]))
        # slip reflex: the object moving in the hand frame over 0.1 s
        rf = h.get("reflex") or None
        # (the pinched point of the object, seen from the wrist; the squeeze's own motion of the pads is allowed for)
        pin = cW + Rrel @ st.setdefault("pin_o", Rrel.T @ (st["c"] - cW))
        st["hist"].append((t, pin, Rrel, self.ap))
        while st["hist"] and t - st["hist"][0][0] > 0.1 + 1e-9:
            st["hist"].pop(0)
        if rf and Nt + Nf > 0.2 and len(st["hist"]) > 2:
            _, c0, R0, ap0 = st["hist"][0]
            ang = math.degrees(math.acos(float(np.clip((np.trace(R0.T @ Rrel) - 1.0) / 2.0, -1.0, 1.0))))
            dap = abs(self.ap - ap0)
            if (np.linalg.norm(pin - c0) > rf["mm"] * 1e-3 + dap
                    or ang > rf["deg"] + math.degrees(dap / h["spread"])) and self.phase != "close":
                if t > st["rfx_t"]:
                    st["rfx_n"] += 1
                st["rfx_t"] = t + rf["T"]
        boost = rf["gain"] if (rf and t < st["rfx_t"]) else 1.0
        Ns = float(np.clip(h["margin"] * need * boost, h["N_min"], h["N_max"]))
        Nm = min(Nt, Nf)
        e = Ns - Nm
        dq = None
        if h.get("pads"):
            # conforming close: with one opposing pad on, each finger whose pad is short flexes on at its own MCP
            P = st["pads"] = self._hold_pads(ctx)
            dq = st.setdefault("dq", [0.0] * self.nf)
            tgt = max(float(h["pads"]), h["pads_share"] * Nf / max(self.nf, 1))
            if max(P[1:]) >= float(h["pads"]) and max(Nt, Nf) < h["N_max"]:
                for i in range(self.nf):
                    if P[1 + i] < tgt:
                        dq[i] = min(dq[i] + min(h["pads_k"] * (tgt - P[1 + i]), h["pads_rate"]) * ctx.dt, h["pads_dq"])
        d = float(np.clip((h["k"] if e > 0 else h["k_open"]) * e, -h["rate"], h["rate"])) * ctx.dt
        if e < 0 and Nm <= 0.05:
            d = 0.0
        self.ap = float(np.clip(self.ap - d, st["floor"], self.w + self.open_margin))
        self.sq = self.w - self.ap
        q = self._hold_q(ctx, self.ap)
        if dq is not None and any(dq):
            k = ctx.kin
            for f, v in zip(_FING, dq):
                n = f"{self.side}_{f}_mcp_flex"
                i = k.index.get(n)
                q[n] = float(q[n] + v) if i is None or not np.isfinite(k.ahi[i]) else float(min(q[n] + v, k.ahi[i]))
        write(ctx, q)
        if h.get("effort") is not None:
            for f in ("thumb",) + _FING[:self.nf]:
                ctx.cmd.effort(f"{self.side}_{f}", float(h["effort"]))
        ctx.cmd.stiff(f"{self.side}_hand", float(h.get("stiff", 1.0)))
        st["need"], st["Ns"], st["Nt"], st["Nf"] = need, Ns, Nt, Nf
        st["ap_min"] = min(st["ap_min"], self.ap)
        if self.phase != "close":
            if st["ref"] is None:
                st["ref"] = (cW, Rrel, t)
            st["Nmin"] = [min(st["Nmin"][0], Nt), min(st["Nmin"][1], Nf)]
            st["Nmax"] = max(st["Nmax"], Nt, Nf)
            st["n"] += 1
            st["sum"] += Nm
            st["short_s"] += ctx.dt if Nm < need else 0.0
        else:
            st["Nmax"] = max(st["Nmax"], Nt, Nf)
        if h.get("log") and t - st.get("log_t", -1.0) >= float(h["log"]) - 1e-9:
            st["log_t"] = t
            ctx.mark(skill=self.name, event="hold_dbg", ph=self.phase, need=round(need, 2), Ns=round(Ns, 2), thumb=round(Nt, 2),
                     fingers=round(Nf, 2), ap_mm=round(self.ap * 1e3, 2), s=round(st["s"], 2), rfx=bool(boost > 1.0))

    def _hold_pads(self, ctx) -> list:
        """Normal force (N) on the object per pad of the pinch: thumb, then each opposing finger in use."""
        hf = hand_forces(ctx, self.side, self.obj)
        return [float(sum(v for k, v in hf.items() if f in k))
                for f in ("Thumb",) + tuple(_PADB[x].split("4")[0] for x in _FING[:self.nf])]

    def _hold_closed(self, ctx) -> bool:
        st = self._hs
        ok = min(st["Nt"], st["Nf"]) >= 0.8 * st["Ns"]
        if self.hold.get("pads"):
            ok = ok and min(st["pads"]) >= float(self.hold["pads"])
        self._ok_t = (getattr(self, "_ok_t", None) or ctx.t) if ok else None
        return self._ok_t is not None and ctx.t - self._ok_t >= 0.15

    def _hold_clock(self, ctx) -> None:
        """Carry speed tied to the measured grip margin: the carry's clock runs at s in [slow, 1] (low-passed: no
        stop-go), full speed while the weaker side presses >= slow_hi x need, slowest at <= slow_lo x need or while
        the slip reflex is on. Implemented as a shift of t0, so every user of (t - t0) sees the same clock."""
        h, st = self.hold, self._hs
        smin = h.get("slow")
        if not smin or smin >= 1.0:
            return
        rho = min(st["Nt"], st["Nf"]) / max(st["need"], 1e-6)
        s = float(np.clip((rho - h["slow_lo"]) / max(h["slow_hi"] - h["slow_lo"], 1e-6), 0.0, 1.0))
        s = smin + (1.0 - smin) * s
        if ctx.t < st["rfx_t"]:
            s = smin
        st["s"] += (s - st["s"]) * min(1.0, ctx.dt / 0.12)
        self.t0 += (1.0 - st["s"]) * ctx.dt
        st["slow_s"] += (1.0 - st["s"]) * ctx.dt

    def _hold_mark(self, ctx, which: str) -> None:
        st = self._hs
        _, cW, Rrel = self._hold_rel(ctx)
        c0, R0, t0 = st["ref"] if st["ref"] is not None else (cW, Rrel, ctx.t)
        ang = math.degrees(math.acos(float(np.clip((np.trace(R0.T @ Rrel) - 1.0) / 2.0, -1.0, 1.0))))
        ctx.mark(skill=self.name, event="hold", which=which, thumb_min_N=round(float(st["Nmin"][0]), 2),
                 fingers_min_N=round(float(st["Nmin"][1]), 2), max_N=round(float(st["Nmax"]), 2),
                 mean_N=round(st["sum"] / max(st["n"], 1), 2), short_s=round(st["short_s"], 2), slow_s=round(st["slow_s"], 2),
                 reflex_n=st["rfx_n"], slip_mm=round(1e3 * float(np.linalg.norm(cW - c0)), 1), slip_deg=round(ang, 1),
                 squeeze_mm=round(1e3 * (self.w - st["ap_min"]), 1), held=bool(min(st["Nt"], st["Nf"]) > 0.2), T=round(ctx.t - t0, 2))

    def step(self, ctx) -> Status:
        t, s = ctx.t, self.side
        qs = self.qs
        if self.effort is not None:
            grip_effort(ctx, s, self.effort, ("thumb",) + _FING[:getattr(self, "nf", 4)])
        if self.phase == "reach" and self._th is not None:
            y, hr, h = np.array(self._spl_reach(t - self.t0), float), self._hold_reach, self._hold
            ui = _M.minjerk(float(np.clip((t - self.t0) / max(hr["Ti"], 1e-3), 0.0, 1.0)))
            ut = _M.minjerk(float(np.clip((t - self.t0 - hr["lead"]) / max(hr["Tpre"] - hr["lead"], 1e-3), 0.0, 1.0)))
            for i in hr["ii"]:
                n = self.names[i]
                y[i] = self.q_start[n] + ui * (h["pick"][n] - self.q_start[n])
            for i in hr["ti"]:
                n = self.names[i]
                y[i] = self.q_start[n] + ut * (h["pick"][n] - self.q_start[n])
            y = self._hold_fix(ctx, "r", t - self.t0, self.Tr, y, 1, self.q_open)
            self._arm(ctx, y)
            write(ctx, blend_q(self.h_start, self.q_open, _M.minjerk(min(1.0, (t - self.t0) / (0.7 * self.Tr)))))
            if t - self.t0 >= self.Tr:
                if self._fix is not None and "r" in self._fix:
                    f = lambda tau, yc=np.array(y, float): yc
                    f.T = self.Tr
                    self._spl_reach = f                   # the close holds the corrected posture
                    self.qs[1] = {n: float(v) for n, v in zip(self.names, y)}      # the carry starts from it
                self._knot_mark(ctx, "pick", self.W_st if self.seek is not None else self.poses[1])
                self.phase, self.t0 = ("seek" if self.seek is not None else "close"), t
        elif self.phase == "reach":
            self._arm(ctx, self._spl_reach(t - self.t0))
            # the hand opens on the way (max aperture ~70 % of the reach, Jeannerod) and is fully open at the pre pose
            write(ctx, blend_q(self.h_start, self.q_open, _M.minjerk(min(1.0, (t - self.t0) / (0.7 * self.Tr)))))
            if t - self.t0 >= self.Tr:
                self.phase, self.t0 = ("seek" if self.seek is not None else "close"), t
        elif self.phase == "seek":
            self._seek(ctx)
        elif self.phase == "close":
            self._arm(ctx, self._spl_reach(self.Tr))
            F = self._F(ctx)
            if not hasattr(self, "ap"):
                self.ap = self.w + self.open_margin
            if self.seek is not None and self.seek.get("both", True):
                # seek: close at v_close until the thumb AND a finger touch (a light block pushed by the first digit
                # slides toward the other; the force loop's slow rate after a single touch timed out)
                hf = hand_forces(ctx, self.side, self.obj)
                th = sum(v for k, v in hf.items() if "Thumb" in k)
                pending = not (th >= 0.3 and F - th >= 0.3)
            else:
                pending = F < 0.5
            if pending and self.ap > self.w - (self.squeeze_max if self.seek is not None else 0.002) \
                    and not getattr(self, "_touched", False):
                # close at a steady pad speed until the first touch (the closing starts and ends smoothly through the
                # finger actuators' own lag)
                self.ap -= self.v_close * ctx.dt
                write(ctx, self.shape.q(self.ap, self.nf))
            else:
                self._touched = True
                self._grip(ctx)
                both = True
                if self.pad_grip is not None:
                    both = self._pg_closed(ctx)
                    F = max(F, 0.8 * self.grip_load * self.mass * 9.81) if both else 0.0
                elif self.hold is not None:
                    both = self._hold_closed(ctx)
                    F = max(F, 0.8 * self.grip_load * self.mass * 9.81) if both else 0.0
                elif self.seek is not None and self.seek.get("both", True):
                    # seek: closed only when the thumb AND a finger carry the object (a 10.8 g block: one digit's
                    # touch alone passed the 0.8 x grip target)
                    hf = hand_forces(ctx, self.side, self.obj)
                    th = sum(v for k, v in hf.items() if "Thumb" in k)
                    both = th >= 0.3 and (F - th) >= 0.3
                    # ... and held for 0.15 s (an impact spike ended the close with 0.1-0.2 N left, block_a5)
                    ok = both and F >= 0.8 * self.grip_load * self.mass * 9.81
                    self._ok_t = (getattr(self, "_ok_t", None) or t) if ok else None
                    both = self._ok_t is not None and t - self._ok_t >= 0.15
                T_out = 1.6 + (float(self.hold["pads_T"]) if self.hold is not None and self.hold.get("pads") else 0.0)
                if (both and F >= 0.8 * self.grip_load * self.mass * 9.81) or t - self.t0 > T_out:
                    ctx.mark(skill=self.name, event="closed", F=round(F, 1), squeeze_mm=round(self.sq * 1e3, 1))
                    if self.hold is not None and self.hold.get("pads"):
                        ctx.mark(skill=self.name, event="hold_close", timeout=not both, T=round(t - self.t0, 2),
                                 pads_N=[round(v, 2) for v in self._hs["pads"]], ap_mm=round(self.ap * 1e3, 2),
                                 conform_deg=[round(math.degrees(v), 1) for v in self._hs.get("dq", [])])
                    self.phase, self.t0 = "carry", t
                    self._spl_carry = self._spline([qs[1], qs[2], qs[3]], [(0.0, 0.62 * self.Tc), (0.38 * self.Tc, 0.62 * self.Tc)])
                    self.q_hov, self.q_down = qs[3], qs[4]
        elif self.phase == "carry":
            y = self._spl_carry(t - self.t0)
            if self.carry_servo is not None:
                y = self._carry_corr(ctx, t - self.t0, y)
            if self._th is not None:
                y = self._hold_fix(ctx, "c", t - self.t0, self.Tc, np.array(y, float), 3, self.q_grip)
            self._arm(ctx, y)
            self._grip(ctx)
            if self.hold is not None:
                self._hold_clock(ctx)
            if t - self.t0 >= self.Tc:
                if self.hold is not None:
                    self._hold_mark(ctx, "carry")
                if self._th is not None:
                    if self._fix is not None and "c" in self._fix:
                        d = self._fix["c"][1]
                        for k in (3, 4, 5):
                            self.qs[k] = {n: self.qs[k][n] + float(dv) for n, dv in zip(self.names, d)}
                        self.q_hov, self.q_down = self.qs[3], self.qs[4]
                    self._knot_mark(ctx, "place", self.poses[3])
                if self.servo and self._F(ctx) > 0.3:
                    o = ctx.scene.obj(self.obj)
                    e = (np.asarray(self.G.p, float) + np.array([0, 0, self.hover])) - np.asarray(o.pos, float)
                    Wh, Wd = self.poses[3], self.poses[4]
                    c2, _, _ = self._chain(ctx, [Pose(Wh.p + e, Wh.R), Pose(Wd.p + np.array([e[0], e[1], e[2]]), Wd.R)],
                                           [self.q_grip, self.q_grip])
                    self.q_hov2, self.q_down = c2[0], c2[1]
                    ctx.mark(skill=self.name, event="servo", err_mm=np.round(e * 1e3, 1).tolist())
                    self.phase, self.t0 = "servo", t
                else:
                    self.q_hov2 = self.q_hov
                    self.phase, self.t0, self.zd = "down", t, 0.0
        elif self.phase == "servo":
            u = _M.minjerk((t - self.t0) / 0.4)
            self._arm(ctx, [self.q_hov[n] + u * (self.q_hov2[n] - self.q_hov[n]) for n in self.names])
            self._grip(ctx)
            if u >= 1.0:
                self.phase, self.t0, self.zd = "down", t, 0.0
        elif self.phase == "down":
            # guarded descent: hover -> down (and up to 3 cm past it), until the support carries the object
            self.zd += self.v_down * ctx.dt * _M.minjerk(min(1.0, (t - self.t0) / 0.25))
            f = self.zd / max(self.hover, 1e-3)
            self._arm(ctx, [self.q_hov2[n] + f * (self.q_down[n] - self.q_hov2[n]) for n in self.names])
            self._grip(ctx)
            Fs = support_force_ext(ctx, self.obj)
            if Fs > 0.5 * self.mass * 9.81 or f > 2.0:
                ctx.mark(skill=self.name, event="touch", support_N=round(Fs, 2), f=round(f, 2))
                if self.hold is not None:
                    self._hold_mark(ctx, "down")
                self.phase, self.t0, self.f_end = "open", t, f
                self.h_rel = commanded(ctx, list(self.q_open))
        elif self.phase == "open":
            f = self.f_end
            self.y_rel = [self.q_hov2[n] + f * (self.q_down[n] - self.q_hov2[n]) for n in self.names]
            self._arm(ctx, self.y_rel)
            u = _M.minjerk((t - self.t0) / 0.3)
            write(ctx, blend_q(self.h_rel, self.q_open, u))
            if u >= 1.0 and (self._F(ctx) < 0.1 or t - self.t0 > 0.8):
                ctx.mark(skill=self.name, event="released")
                self.phase, self.t0 = "retreat", t
        elif self.phase == "retreat":
            u = _M.minjerk((t - self.t0) / 0.5)
            self._arm(ctx, [a + u * (qs[5][n] - a) for a, n in zip(self.y_rel, self.names)])
            write(ctx, self.q_open)
            if u >= 1.0:
                if self._th is not None and self._th.get("upright"):
                    self.phase, self.t0 = "upright", t
                else:
                    return self._done(ctx) if self.sync else Status.DONE
        elif self.phase == "upright":
            # trunk_hold["upright"]: the trunk ramps home with the hand carried back; the idle arm returns last
            tau = (t - self.t0) / self.T_up
            u, ui = _M.minjerk(min(1.0, tau)), _M.minjerk(float(np.clip((tau - 0.4) / 0.6, 0.0, 1.0)))
            idle = set(self._hold["idle"])
            self._arm(ctx, [qs[5][n] + (ui if n in idle else u) * (self.q_up[n] - qs[5][n]) for n in self.names])
            write(ctx, self.q_open)
            if tau >= 1.0:
                return self._done(ctx)
        return Status.RUNNING


def blend_q(a: dict, b: dict, s: float) -> dict:
    return {k: a.get(k, b[k]) + s * (b[k] - a.get(k, b[k])) for k in b}
