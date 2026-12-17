"""Family `legacy`: today's skills behind the family interface (API.md section 2): the baseline every family must beat.

Three adapters, picked by the object's size and shape (the catalog entry's bounding box; nothing tuned per object):

    wrap   skills.grasp WrapGrasp -> Hold -> Release on the hand's "wrap" shape (validation/grasp_wrap.py's C-approach,
           thumb on the body), the bottle_wrap_lift harness spec's plan and numbers (Reach with the trunk, forearm-table
           clearance 6 mm, 2 cm approach from above, thumb opened 20 deg; palm at h = min(5 cm, 0.6 height)).
           For bodies whose wrap radius is 15-50 mm and height >= 50 mm (round or square in plan).
    pinch  skills.pinch TripodPinch -> PinchHold (the hand lane; the bench's Carry moves the arm) -> a lower-to-contact
           PinchCarry place -> PinchRelease, the cap_pinch_carry spec's numbers (F_tip 1 N, touch_hold, k_force 0.6,
           depth grip at hand stiffness 0.5; the reach with the trunk, as the wrap: the bench spot is 12 cm farther
           than that spec's cap). For objects whose largest extent is <= 60 mm.
    slab   skills.slab SlabShape / SlabGrasp -> SlabHold -> SlabPlace -> SlabRelease, the tv_remote plan's TUNE (the
           tilt-up into a cradle). For flat objects lying flat: height <= 30 mm, length >= 80 mm, width >= 40 mm.

Only what a policy sees is used: the scene model (ctx.scene: pose, radius profile, mass from the XML copy), the hand
layer, the catalog entry. The adapters are deliberately the existing code's own defaults, not re-tuned for the bench.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.grasp import api

FAMILY = "legacy"
GRASP_TYPES = [1, 14, 33]          # wrap (large diameter), tripod, and the slab cradle (closest Feix: 33 inferior pincer)
VERSION = "1"
TUNE = {
    # wrap (hoigenbench/harness/specs/bottle_wrap_lift.yaml defaults)
    "wrap_h": 0.05, "wrap_h_frac": 0.6, "approach_up": 0.02, "thumb_open_deg": 20.0, "forearm_clear": 0.006,
    "wrap_r_min": 0.015, "wrap_r_max": 0.05, "wrap_min_height": 0.05,
    # pinch (hoigenbench/harness/specs/cap_pinch_carry.yaml defaults)
    "pinch_max_extent": 0.06, "pinch_h_frac": 0.5, "pinch_h_max": 0.011, "F_tip_N": 1.0, "k_force": 0.6,
    "F_floor_N": 1.0, "stiff_hand": 0.5,
    # slab (hoigenbench/agents/adl/plans/tv_remote.py TUNE)
    "slab_max_h": 0.03, "slab_min_l": 0.08, "slab_min_w": 0.04,      # the remote: 170 x 47 x 22 mm
}


def _mode(obj: dict, tune: dict | None = None) -> str | None:
    T = {**TUNE, **(tune or {})}
    d = api.dims(obj)
    ex, ey, ez = d["size"]
    if d["largest"] <= T["pinch_max_extent"]:
        return "pinch"
    if ez <= T["slab_max_h"] and max(ex, ey) >= T["slab_min_l"] and min(ex, ey) >= T["slab_min_w"]:
        return "slab"
    r = 0.5 * min(ex, ey)
    if T["wrap_r_min"] <= r <= T["wrap_r_max"] and ez >= T["wrap_min_height"]:
        return "wrap"
    return None


def applicable(obj: dict, intent: str = "lift-hold-place") -> float:
    """0.3 when one of the three adapters can try the object (a baseline, never the natural choice), else 0."""
    if not api.is_benchable(obj):
        return 0.0
    return 0.3 if _mode(obj) else 0.0


def grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict) -> api.GraspSteps:
    mode = _mode(obj, tune)
    if mode == "wrap":
        return _wrap(obj, name, side, ctx, tune)
    if mode == "pinch":
        return _pinch(obj, name, side, ctx, tune)
    if mode == "slab":
        return _slab(obj, name, side, ctx, tune)
    raise ValueError(f"legacy: no adapter for {obj.get('name')} (dims {api.dims(obj)['size']})")


# ---- wrap ------------------------------------------------------------------------------------------------------------
def _wrap(obj, name, side, ctx, T):
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.reach import Reach
    o = ctx.scene.obj(name)
    h = float(min(T["wrap_h"], T["wrap_h_frac"] * o.height))
    r = float(o.radius_at(h))
    shape = ctx.hands[side].shape("wrap", radius=r, obj=o, thumb="body")
    hold = f"{side}_hold"
    steps = [
        Step(f"{side}_reach", Reach(side, goal=lambda c: shape.candidates(c.scene.obj(name), h=h), shape=shape,
                                    size=2 * r, trunk=True, obj=name, forearm_clear=T["forearm_clear"],
                                    approach_up=T["approach_up"], thumb_open_deg=T["thumb_open_deg"]), lane=side),
        Step(f"{side}_grasp", WrapGrasp(side, name, shape), lane=side, after=f"{side}_reach", overlap_s=0.2),
        Step(hold, Hold(side, name, shape, mass_kg=float(o.mass)), lane=f"{side}_hand", after=f"{side}_grasp",
             until=api.hold_until(name)),
    ]

    def release(after):
        return [Step(f"{side}_release", Release(side, name, shape), lane=side, after=after, when=api.step_over(hold))]

    return api.GraspSteps(steps, hold, release, grasp_type=1, shape=shape,
                          meta={"adapter": "wrap", "h": round(h, 4), "radius": round(r, 4)})


# ---- pinch -----------------------------------------------------------------------------------------------------------
def _pinch(obj, name, side, ctx, T):
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Reach
    from hoigenbench.grasp.protocol import SetFlag
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.reach import level
    o = ctx.scene.obj(name)
    h = float(min(T["pinch_h_max"], T["pinch_h_frac"] * o.height))
    r = float(o.radius_at(h))
    shape = ctx.hands[side].shape("tripod", radius=r, h=h, preload=(0.004, 0.004))
    hold = f"{side}_pinch_hold"
    grip_kw = {"stiff_hand": T["stiff_hand"]}
    steps = [
        Step(f"{side}_reach", Reach(side, goal=lambda c: shape.wrist_for(c.scene.obj(name), region=(h, None)),
                                    shape=shape, size=2 * r, obj=name, standoff=0.05, stiff_arrive=1.0, trunk=True),
             lane=side),
        Step(f"{side}_pinch", TripodPinch(side, name, shape, F_tip_N=T["F_tip_N"], touch_hold=True,
                                          k_force=T["k_force"], window_s=3.0), lane=side, after=f"{side}_reach"),
        Step(hold, PinchHold(side, name, shape, grip_mode="depth", **grip_kw), lane=f"{side}_hand",
             after=f"{side}_pinch", until=api.hold_until(name)),
    ]

    def place(n, spot_xy, yaw_deg, *, after):
        # the validated pinch place lowers to contact with PinchCarry, which takes the hand: end the hold first
        def goal(c):
            return Pose(np.array([spot_xy[0], spot_xy[1], c.scene.table_z - 0.002]), level(c.scene.obj(name).R))
        return [Step(f"{side}_pinch_handover", SetFlag(api.release_key(name)), lane=f"{side}_marker", after=after),
                Step(n, PinchCarry(side, name, goal=goal, T=1.0, lower_to_contact=True, shape=shape, grip_mode="depth",
                                   F_floor_N=T["F_floor_N"], grip_kw=grip_kw), lane=side, after=after,
                     when=api.step_over(hold))]

    def release(after):
        return [Step(f"{side}_release", PinchRelease(side, name, shape), lane=side, after=after,
                     when=api.step_over(hold))]

    return api.GraspSteps(steps, hold, release, place=place, grasp_type=14, shape=shape,
                          meta={"adapter": "pinch", "h": round(h, 4), "radius": round(r, 4)})


# ---- slab ------------------------------------------------------------------------------------------------------------
SLAB_TUNE = dict(thumb_back=0.022, reach_up=0.012, reach_standoff=0.04, reach_lead=0.02, reach_arrive_m=0.012,
                 shape_kw={"thumb_z": 0.026, "hook_deg": 0.0, "tip_in": -0.004},
                 grasp_kw={"thumb_N": [1.0, 2.5], "F_finger": [1.5, 3.5], "roll_deg": 50.0, "tilt_done_deg": 30.0,
                           "thumb_flex_rad": 1.0,
                           "thumb_vec": [["thumb_cmc_abd", 0.7], ["thumb_cmc_flex", 0.2], ["thumb_mcp_flex", 0.3],
                                         ["thumb_ip_flex", 0.6]]})


def _slab(obj, name, side, ctx, T):
    from hoigenbench.skills.executor import Retry, Step
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.slab import SlabGrasp, SlabHold, SlabPlace, SlabRelease, SlabShape
    S = SLAB_TUNE
    o = ctx.scene.obj(name)
    btn = (o.extra.get("button") or {})
    bpos = btn.get("pos", btn.get("centre"))
    shape = SlabShape(ctx, side, name, thumb_x=(float(bpos[0]) - S["thumb_back"]) if bpos is not None else None,
                      **S["shape_kw"])
    sh = "RightArm" if side == "R" else "LeftArm"
    shape.shoulder = np.asarray(ctx.obs["link_pos"][ctx.info["link_names"].index(sh)], float)
    hold = f"{side}_hold"
    steps = [
        Step(f"{side}_reach", Reach(side, goal=lambda c: shape.wrist_for(c.scene.obj(name), up=S["reach_up"]), shape=shape,
                                    size=shape.dims["W"], trunk=True, obj=name, standoff=S["reach_standoff"],
                                    lead=S["reach_lead"], arrive_m=S["reach_arrive_m"]), lane=side,
             on_fail=Retry(f"{side}_reach", max=1)),
        Step(f"{side}_grasp", SlabGrasp(side, name, shape, **S["grasp_kw"]), lane=side, after=f"{side}_reach",
             overlap_s=0.1, on_fail=Retry(f"{side}_reach", max=1)),
        Step(hold, SlabHold(side, name, shape), lane=f"{side}_hand", after=f"{side}_grasp", until=api.hold_until(name)),
    ]

    def place(n, spot_xy, yaw_deg, *, after):
        from hoigenbench.grasp.protocol import SetFlag
        # SlabPlace claims the hand (it rolls the slab flat with the fingers): end the hold first
        return [Step(f"{side}_slab_handover", SetFlag(api.release_key(name)), lane=f"{side}_marker", after=after),
                Step(n, SlabPlace(side, name, shape, spot_xy=list(spot_xy), yaw_deg=yaw_deg), lane=side, after=after,
                     when=api.step_over(hold))]

    def release(after):
        return [Step(f"{side}_release", SlabRelease(side, name, shape), lane=side, after=after, when=api.step_over(hold))]

    return api.GraspSteps(steps, hold, release, place=place, grasp_type=33, shape=shape,
                          meta={"adapter": "slab", "dims": {k: round(float(v), 4) for k, v in shape.dims.items()
                                                            if isinstance(v, (int, float))}})
