"""`a33_latch_bag` (for ADL-093 "Pack a child's lunch bag" and ADL-025 "Pack wallet, keys, and
phone into a bag"): a box-shaped bag with a hinged lid held shut by a SLIDE LATCH that stands in for the zipper.
Used by tasks/pack_lunch_bag (ADL-093) and the
handbag task of ADL-025. The latch is ordinary physics: a passive hinge and a passive slider with
frictionloss, the tooth over the lid's tab by contact; no equality, no hook that acts.

    - {name: bag, type: a33_latch_bag, on_table: [x, y], yaw_deg: 0, params: {inner: [0.22, 0.15, 0.17]}}

Parts (one object; frames z up):
* body `<name>` (free): a floor and four walls (boxes) round an open-top interior `inner` (x width, y depth, z height).
* lid `<name>_lid`: a child body on a passive HINGE along the back top edge (axis x); q = 0 closed (the joint's lower
  limit, as the lid lying on the walls: parent-child contacts are filtered), q > 0 the front lifts (opens toward the
  back). Hinge damping + frictionloss only (a fabric flap's give: a passive hinge with damping and
  frictionloss inside one object is ordinary physics). A TAB sticks out 12 mm in front of the lid's front edge near
  its +x end.
* slider `<name>_slider`: a child body on a passive SLIDE joint along the front top edge (x), q in [0, travel]:
  q = travel CLOSED (at the +x end), q = 0 OPEN. Its pull tab hangs on the front face (what the fingers pinch); its
  TOOTH reaches over the lid's tab at the closed end, so a lid pushed up hits the tooth (contact only, slider and lid
  are siblings and collide); slid toward -x the tooth leaves the tab and the lid is free. Frictionloss = the pull
  force a zipper slider needs [E].
No equality, no hook, no state write: every part moves by contact and gravity.
Logged: object `<name>` (body frame), extra/<name>_lid_q (rad) and extra/<name>_slider_q (m) from a READ-ONLY QHook
(a9_toilet's pattern; it applies no force and writes no state, it only reports the two joints' qpos once per
logged frame; constants "joints" name them); entities `<name>` (body), `<name>_lid` (lid + tab), `<name>_slider` (tab + tooth).

Numbers ([U] unverified, [E] estimate, [C] chosen):
* inner 0.22 x 0.15 x 0.17 m, walls 8 mm, mass 0.30 kg body / 0.05 kg lid: an insulated child's lunch bag (sold at
  ~23-25 x 15-18 x 20-23 cm outside, 0.2-0.4 kg) [E / U listings]; rigid walls (stand-in: the padded fabric's give
  is dropped).
* lid hinge damping 0.01 N m s/rad, frictionloss 0.01 N m [E: a fabric fold].
* slider travel = inner width - 0.04 m; frictionloss 2.0 N [E: a #5 coil zipper slider runs at ~1-3 N by hand; no
  published operating-force standard found], mass 8 g [E], tooth overlap over the tab 8 mm [C].
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._geom import f, fv
from .base import BuildContext, Hook, ObjectParts, register

BAG: dict[str, Any] = {
    "inner": (0.22, 0.15, 0.17), "wall": 0.008, "mass": 0.30, "lid_mass": 0.05, "slider_mass": 0.008,
    "lid_damping": 0.01, "lid_frictionloss": 0.01, "lid_range_deg": 120.0,
    "slider_frictionloss": 2.0, "slider_damping": 0.5, "tab_len": 0.012, "tab_w": 0.025, "overlap": 0.008,
    "rgba": (0.85, 0.35, 0.40, 1.0), "lid_rgba": (0.80, 0.30, 0.36, 1.0), "slider_rgba": (0.15, 0.15, 0.18, 1.0),
}
CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'


class QHook(Hook):
    """Reports joint positions (obs extras: rad for the hinge, m for the slide). Applies no force (a9_toilet's)."""

    def __init__(self, keys: dict[str, str]):
        self.keys = keys
        self.adr: dict[str, int] = {}

    def bind(self, model, data) -> None:
        import mujoco
        for k, j in self.keys.items():
            self.adr[k] = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])

    def extra(self, model, data) -> dict[str, Any]:
        return {k: float(data.qpos[a]) for k, a in self.adr.items()}


def _box(name, half, pos, rgba, extra=""):
    return (f'<geom name="{name}" type="box" size="{fv(half)}" pos="{fv(pos)}" {CONTACT} rgba="{fv(rgba)}" '
            f'{extra}/>')


@register("a33_latch_bag")
def build_latch_bag(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**BAG, **(params or {})}
    W, D, H = (float(v) for v in p["inner"])
    t = float(p["wall"])
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float).copy()
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    zt = t + H                                    # top of the walls (body frame)
    m = float(p["mass"])
    ox, oy, oz = W + 2 * t, D + 2 * t, zt
    I = (m * (oy ** 2 + oz ** 2) / 12, m * (ox ** 2 + oz ** 2) / 12, m * (ox ** 2 + oy ** 2) / 12)
    rg, lr, sr = p["rgba"], p["lid_rgba"], p["slider_rgba"]
    walls = [
        _box(f"{name}_floor", (ox / 2, oy / 2, t / 2), (0, 0, t / 2), rg),
        _box(f"{name}_wall_front", (ox / 2, t / 2, H / 2), (0, -(D + t) / 2, t + H / 2), rg),
        _box(f"{name}_wall_back", (ox / 2, t / 2, H / 2), (0, (D + t) / 2, t + H / 2), rg),
        _box(f"{name}_wall_left", (t / 2, D / 2, H / 2), (-(W + t) / 2, 0, t + H / 2), rg),
        _box(f"{name}_wall_right", (t / 2, D / 2, H / 2), ((W + t) / 2, 0, t + H / 2), rg),
    ]
    # lid: hinge on the back top edge (range in RADIANS: the scene compiles angle="radian"; R8 2026-11-22: lid_range_deg
    # was written raw = 0..120 rad, no open stop); the lid frame sits on the hinge axis, the plate extends toward -y
    lt = t
    tl, tw, ov = float(p["tab_len"]), float(p["tab_w"]), float(p["overlap"])
    tab_x = W / 2 - 0.005 - tw / 2
    lid = (f'<body name="{name}_lid" pos="0 {f(oy / 2)} {f(zt)}">\n'
           f'    <joint name="{name}_lid_hinge" type="hinge" axis="-1 0 0" range="0 {f(math.radians(float(p["lid_range_deg"])))}" '
           f'limited="true" damping="{f(float(p["lid_damping"]))}" frictionloss="{f(float(p["lid_frictionloss"]))}" '
           f'armature="0.0005"/>\n'
           f'    <inertial pos="0 {f(-oy / 2)} {f(lt / 2)}" mass="{f(float(p["lid_mass"]))}" '
           f'diaginertia="{fv((1e-4, 1e-4, 2e-4))}"/>\n'
           f'    {_box(f"{name}_lid_plate", (ox / 2, oy / 2, lt / 2), (0, -oy / 2, lt / 2), lr)}\n'
           f'    {_box(f"{name}_lid_tab", (tw / 2, tl / 2, lt / 2), (tab_x, -oy - tl / 2, lt / 2), lr)}\n'
           f'  </body>')
    # slider: on the front face's top edge; q = 0 open (x = x_open), q = travel closed (tooth over the tab)
    travel = W - 0.04
    x_closed = tab_x
    x_open = x_closed - travel
    yf = -oy / 2                                  # front face of the front wall
    sw = 0.016                                    # slider body width along x [E]
    slider = (f'<body name="{name}_slider" pos="{f(x_open)} {f(yf)} {f(zt)}">\n'
              f'    <joint name="{name}_slider_slide" type="slide" axis="1 0 0" range="0 {f(travel)}" limited="true" '
              f'frictionloss="{f(float(p["slider_frictionloss"]))}" damping="{f(float(p["slider_damping"]))}" '
              f'armature="0.01"/>\n'
              f'    <inertial pos="0 {f(-0.008)} {f(-0.01)}" mass="{f(float(p["slider_mass"]))}" '
              f'diaginertia="{fv((1e-6, 1e-6, 1e-6))}"/>\n'
              # body on the front face below the top edge
              f'    {_box(f"{name}_slider_body", (sw / 2, 0.004, 0.008), (0, -0.004, -0.010), sr)}\n'
              # pull tab hanging below it (the pinch target)
              f'    {_box(f"{name}_slider_pull", (0.006, 0.002, 0.012), (0, -0.010, -0.030), sr)}\n'
              # tooth: up past the lid's top and back over the tab (clear of the tab by 1 mm)
              f'    {_box(f"{name}_slider_post", (sw / 2, 0.003, (lt + 0.004) / 2), (0, -tl - 0.003 - 0.001, (lt + 0.004) / 2), sr)}\n'
              f'    {_box(f"{name}_slider_tooth", (sw / 2, (tl + 0.007 - (tl - ov)) / 2, 0.0025), (0, (-(tl + 0.007) - (tl - ov)) / 2, lt + 0.001 + 0.0025), sr)}\n'
              f'  </body>')
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(zt / 2)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  '
           + "\n  ".join(walls) + "\n  " + lid + "\n  " + slider + "\n</body>")
    const = {"entity": name, "kind": "latch_bag", "builder": "a33_latch_bag", "inner": [W, D, H], "wall": t,
             "mass": m, "interior_box_local": {"lo": [-W / 2, -D / 2, t], "hi": [W / 2, D / 2, zt]},
             "joints": {"lid": {"name": f"{name}_lid_hinge", "closed": 0.0, "range_deg": float(p["lid_range_deg"])},
                        "slider": {"name": f"{name}_slider_slide", "open": 0.0, "closed": travel, "travel": travel}},
             "tab_x_local": tab_x,
             "refs": ["insulated lunch bags ~23-25 x 15-18 x 20-23 cm, 0.2-0.4 kg (listings) [U]",
                      "zipper slider pull ~1-3 N by hand [E]"]}
    return ObjectParts(name=name, worldbody=xml,
                       entities={name: [name], f"{name}_lid": [f"{name}_lid"], f"{name}_slider": [f"{name}_slider"]},
                       object_frames={name: name}, constants={name: const},
                       hooks=[QHook({f"{name}_lid_q": f"{name}_lid_hinge", f"{name}_slider_q": f"{name}_slider_slide"})],
                       init_qpos={f"{name}_slider_slide": [travel]})
