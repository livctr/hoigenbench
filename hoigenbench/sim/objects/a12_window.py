"""Single-hung (double-hung style) window with a balanced lower sash and a cam sash lock (ADL-087
close_window). New file; scene.py discovers it. Unique type name `a12_window`. No existing builder changes.

    - name: window
      type: a12_window
      pos: [0.0, 0.40, 0.0]          # on the floor, at the wall's INTERIOR face, under the middle of the opening
      yaw_deg: 0
      params: {start_q: 0.15}

Frame: origin on the floor at the interior wall face under the opening's centre; x to the right (seen from the room),
y into the wall (away from the person), z up. One static body (`<name>`: the wall around the opening, the interior stool,
the window sill, the fixed UPPER sash and the lock's KEEPER on its meeting rail) with two moving parts:
  * LOWER SASH (`<name>_sash`, logged): a vertical slide joint (q = how far it is raised, m; 0 = closed, resting on its
    stop at the sill; range [0, travel]). A sash balance is modelled as the joint's own MJCF spring (block-and-tackle
    balances are springs in the jambs): a soft spring whose preload carries the sash weight, net force within
    +-k * travel / 2 over the travel; the jamb weatherstrip friction is the joint's frictionloss and a viscous damping;
    nothing else. It starts raised `start_q` (the ADL: about 15 cm). Two sash lifts (hook handles) on the bottom rail.
  * CAM LOCK (`<name>_lock`, logged): a cam-action sash lock on top of the lower sash's meeting rail (child of the sash):
    a hinge about the vertical (q = cam angle, rad; 0 = unlocked, the handle pointing left, the blade over the lower
    sash; +q turns the handle through the front to the right; range [0, pi], stops at both ends). Its blade swings over
    the upper sash's meeting rail and slides UNDER the keeper's lip only when the lower sash is down (blade top 4.5 mm
    above the rail, lip 7.5 mm above it: <= 3 mm of sash rise); then a raised sash is blocked by the lip (locked). A cam
    turned while the sash is up meets the keeper's top when the sash comes down (the sash stops ~8 mm open).
Nothing is scripted: the sash, the cam and their stops move only by contact, gravity and the joints' own passive spring /
friction / damping. Obs extras (QHook, read only): `<name>_sash_q` (m), `<name>_lock_q` (rad).

Numbers (labels: [V] read on the source, [V-cit] seen in a secondary source / search summary, [D] derived,
[E] estimate, [C] chosen):
  sill 0.80 m above the floor [E: residential sills 24-36 in (0.61-0.91 m); IRC R312.2 asks >= 24 in above the floor for
    window-fall protection [V-cit]]; opening 0.80 m wide, two sashes 0.64 m tall each (a 2'8" x 4'2" unit) [E: common
    double-hung sizes 24-36 in wide, sashes 20-30 in tall]; sash 35 mm thick (1-3/8 in, the standard sash thickness)
    [V-cit]; stiles 50 mm, meeting rail 40 mm, bottom rail 70 mm [E]; wall 0.16 m thick (2x6 stud + drywall) [E];
    the lower sash's inner face 0.06 m behind the interior wall face (jamb extension) [E]; stool 0.05 m proud [E]
  lower sash 6.0 kg [E: a 0.8 x 0.64 m wood sash with single / double glazing 5-8 kg]; balance: k = 10 N/m with the
    net force zero at 0.15 m (+-1.6 N over the 0.32 m travel) [C: a balanced sash stays where it is put]; jamb friction
    12 N (frictionloss) [E: the sash holds its position against the +-1.6 N imbalance; the push to close it is below
    ADA 2010 309.4's 22.2 N ceiling for operable parts [V] (a ceiling, not a window standard)]; damping 20 N s/m [C: a
    pushed sash does not coast: it stops within ~1 cm of a 0.3 m/s push being released]
  cam lock: blade 28 mm, handle 50 mm to its knob [E: a common cam-action sash lock 2-1/2 in long]; turn 180 deg to the
    stops [V-cit: cam sash locks rotate 180 deg]; friction 0.08 N m (~1.6 N at the knob) [E]; moving cam 35 g [E: zinc
    die-cast locks 40-60 g with the base]; keeper lip 3.5 mm thick, 7.5 mm above the rail [D: the 3 mm closing tolerance]
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

FIX_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
PROP_CONTACT = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
                'contype="16" conaffinity="17" group="0"')
WALL_RGBA = "0.90 0.89 0.86 1"
TRIM_RGBA = "0.97 0.97 0.95 1"
SASH_RGBA = "0.96 0.96 0.94 1"
GLASS_RGBA = "0.70 0.82 0.90 0.35"
METAL_RGBA = "0.78 0.70 0.45 1"      # brass-coloured lock
STOP_SOLREF = "0.005 1"

WINDOW_DEFAULTS: dict[str, Any] = {
    "wall_len": 1.8, "wall_h": 2.3, "wall_t": 0.16,
    "open_w": 0.80, "sill_z": 0.80, "sash_h": 0.64, "recess": 0.06, "sash_t": 0.035, "sash_gap": 0.002,
    "side_clear": 0.002, "stile": 0.05, "meet_rail": 0.04, "bottom_rail": 0.07, "glass_t": 0.004,
    "stool_proud": 0.05, "stool_t": 0.025,
    "lift_x": 0.22, "lift": [0.06, 0.022, 0.018],
    "sash_mass": 6.0, "start_q": 0.15, "travel": 0.32, "balance_k": 10.0, "balance_q0": 0.15,
    "sash_friction": 12.0, "sash_damping": 20.0, "sash_armature": 0.0,
    "lock_pivot_dy": 0.012, "blade_len": 0.028, "blade_w": 0.010, "blade_z": [0.0015, 0.0045],
    "handle_len": 0.050, "lock_friction": 0.08, "lock_damping": 0.002, "lock_armature": 2e-5, "lock_mass": 0.035,
    "start_lock": 0.0,
    "keeper_half_w": 0.022, "keeper_y": [0.004, 0.032], "keeper_post_y0": 0.026, "keeper_lip_z": [0.0075, 0.011],
}


class QHook(Hook):
    """Reports joint positions (obs extras). Applies no force."""

    def __init__(self, keys: dict[str, str]):
        self.keys = keys
        self.adr: dict[str, int] = {}

    def bind(self, model, data) -> None:
        import mujoco
        for k, j in self.keys.items():
            self.adr[k] = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])

    def extra(self, model, data) -> dict[str, Any]:
        return {k: float(data.qpos[a]) for k, a in self.adr.items()}


def _box(name, lo, hi, rgba, contact, mass=None) -> str:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return (f'<geom name="{name}" type="box" pos="{fv((lo + hi) / 2)}" size="{fv((hi - lo) / 2)}" rgba="{rgba}" '
            f'{contact}{m}/>')


def _rotz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def window_layout(d: dict) -> dict:
    """Key coordinates in the window frame (shared by the builder, the rubric's constants and the rigs)."""
    hw = d["open_w"] / 2
    y_in = d["recess"]
    y_out = y_in + d["sash_t"]                      # the lower sash's outer face
    y_up0 = y_out + d["sash_gap"]                   # the upper sash's inner face
    z_m = d["sill_z"] + d["sash_h"]                 # meeting-rail top when closed
    piv = (0.0, y_out - d["lock_pivot_dy"], z_m)    # cam pivot at q = 0 (on the rail top)
    return {"hw": hw, "y_in": y_in, "y_out": y_out, "y_up0": y_up0, "z_m": z_m, "pivot": piv}


@register("a12_window")
def build_a12_window(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**WINDOW_DEFAULTS, **(params or {})}
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    R0 = _rotz(q0)
    L = window_layout(d)
    hw, y_in, y_out, y_up0, z_m = L["hw"], L["y_in"], L["y_out"], L["y_up0"], L["z_m"]
    WL, WH, WT = d["wall_len"] / 2, d["wall_h"], d["wall_t"]
    zs, H, st = d["sill_z"], d["sash_h"], d["sash_t"]
    head = zs + 2 * H
    stl, mr, br, gt = d["stile"], d["meet_rail"], d["bottom_rail"], d["glass_t"]
    # ---- static: wall around the opening, stool, window sill, upper sash, keeper
    stz = zs - d["stool_t"]
    base = [
        _box(f"{name}_wall_l", (-WL, 0, 0), (-hw, WT, WH), WALL_RGBA, FIX_CONTACT),
        _box(f"{name}_wall_r", (hw, 0, 0), (WL, WT, WH), WALL_RGBA, FIX_CONTACT),
        _box(f"{name}_wall_lo", (-hw, 0, 0), (hw, WT, stz), WALL_RGBA, FIX_CONTACT),
        _box(f"{name}_wall_hi", (-hw, 0, head), (hw, WT, WH), WALL_RGBA, FIX_CONTACT),
        _box(f"{name}_stool", (-hw - 0.06, -d["stool_proud"], stz), (hw + 0.06, y_in, zs), TRIM_RGBA, FIX_CONTACT),
        _box(f"{name}_sill", (-hw, y_in, stz), (hw, WT, zs - 0.002), TRIM_RGBA, FIX_CONTACT),
    ]
    # upper sash (fixed): meeting rail [z_m - mr, z_m], stiles, top rail, glass toward its outer side
    uy0, uy1 = y_up0, y_up0 + st
    sw = hw - d["side_clear"]
    base += [
        _box(f"{name}_up_meet", (-sw, uy0, z_m - mr), (sw, uy1, z_m), SASH_RGBA, FIX_CONTACT),
        _box(f"{name}_up_top", (-sw, uy0, head - 0.05), (sw, uy1, head), SASH_RGBA, FIX_CONTACT),
        _box(f"{name}_up_stile_l", (-sw, uy0, z_m), (-sw + stl, uy1, head - 0.05), SASH_RGBA, FIX_CONTACT),
        _box(f"{name}_up_stile_r", (sw - stl, uy0, z_m), (sw, uy1, head - 0.05), SASH_RGBA, FIX_CONTACT),
        _box(f"{name}_up_glass", (-sw + stl, uy1 - 0.012 - gt, z_m), (sw - stl, uy1 - 0.012, head - 0.05),
             GLASS_RGBA, FIX_CONTACT),
    ]
    # keeper on the upper meeting rail (x centred): a lip over the region the blade reaches when turned, a back post
    kx = d["keeper_half_w"]
    ky0, ky1 = y_out + d["keeper_y"][0], y_out + d["keeper_y"][1]
    lz0, lz1 = z_m + d["keeper_lip_z"][0], z_m + d["keeper_lip_z"][1]
    base += [
        _box(f"{name}_keeper_lip", (-kx, ky0, lz0), (kx, ky1, lz1), METAL_RGBA, FIX_CONTACT),
        _box(f"{name}_keeper_post", (-kx, y_out + d["keeper_post_y0"], z_m), (kx, ky1, lz0), METAL_RGBA, FIX_CONTACT),
    ]
    # ---- lower sash: body frame at (0, y_in, zs) + q z; geoms in that frame (y from 0 to st)
    ms = d["sash_mass"]
    sg = [
        ("bottom", (-sw, 0, 0), (sw, st, br), 0.30),
        ("meet", (-sw, 0, H - mr), (sw, st, H), 0.22),
        ("stile_l", (-sw, 0, br), (-sw + stl, st, H - mr), 0.12),
        ("stile_r", (sw - stl, 0, br), (sw, st, H - mr), 0.12),
        ("glass", (-sw + stl, st / 2 - gt / 2, br), (sw - stl, st / 2 + gt / 2, H - mr), 0.24),
    ]
    sash_geoms = [_box(f"{name}_sash_{n}", lo, hi, GLASS_RGBA if n == "glass" else SASH_RGBA, PROP_CONTACT,
                       mass=ms * w) for n, lo, hi, w in sg]
    lx, (lw, ld, lh) = d["lift_x"], d["lift"]
    for s, xs in (("l", -lx), ("r", lx)):     # sash lifts: hook handles on the bottom rail's inner face
        sash_geoms.append(_box(f"{name}_sash_lift_{s}", (xs - lw / 2, -ld, br - 0.030 - lh), (xs + lw / 2, 0.0, br - 0.030),
                               METAL_RGBA, PROP_CONTACT, mass=0.02))
    k, qb = d["balance_k"], d["balance_q0"]
    sref = qb + ms * 9.81 / k                     # spring force k (sref - q) = m g at q = balance_q0
    # cam lock (child of the sash), pivot on the meeting-rail top
    pv = np.array(L["pivot"]) - np.array([0.0, y_in, zs])     # pivot in the sash frame
    bl, bw, (bz0, bz1) = d["blade_len"], d["blade_w"], d["blade_z"]
    hl = d["handle_len"]
    mlk = d["lock_mass"]
    lock_xml = (f'<body name="{name}_lock" pos="{fv(pv)}">'
                f'<joint name="{name}_lock_hinge" type="hinge" axis="0 0 1" range="0 {f(math.pi)}" limited="true" '
                f'frictionloss="{f(d["lock_friction"])}" damping="{f(d["lock_damping"])}" '
                f'armature="{d["lock_armature"]:.3g}" solreflimit="{STOP_SOLREF}"/>'
                f'<geom name="{name}_lock_hub" type="cylinder" pos="0 0 0.006" size="0.008 0.006" rgba="{METAL_RGBA}" '
                f'{PROP_CONTACT} mass="{f(mlk * 0.4)}"/>'
                + _box(f"{name}_lock_blade", (-bw / 2, -bl, bz0), (bw / 2, 0.0, bz1), METAL_RGBA, PROP_CONTACT,
                       mass=mlk * 0.3)
                + _box(f"{name}_lock_handle", (-hl, -0.004, 0.007), (-0.006, 0.004, 0.013), METAL_RGBA, PROP_CONTACT,
                       mass=mlk * 0.2)
                + f'<geom name="{name}_lock_knob" type="sphere" pos="{fv((-hl, 0, 0.012))}" size="0.006" '
                  f'rgba="{METAL_RGBA}" {PROP_CONTACT} mass="{f(mlk * 0.1)}"/>'
                + "</body>")
    sash_xml = (f'<body name="{name}_sash" pos="{fv((0.0, y_in, zs))}">'
                f'<joint name="{name}_sash_slide" type="slide" axis="0 0 1" range="0 {f(d["travel"])}" limited="true" '
                f'stiffness="{f(k)}" springref="{f(sref)}" damping="{f(d["sash_damping"])}" '
                f'frictionloss="{f(d["sash_friction"])}" armature="{d["sash_armature"]:.3g}" solreflimit="{STOP_SOLREF}"/>'
                + "".join(sash_geoms) + lock_xml + "</body>")
    xml = f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">' + "".join(base) + sash_xml + "</body>"
    W = lambda v: [float(x) for x in (p0 + R0 @ np.asarray(v, float))]        # noqa: E731  window frame -> world
    const = {
        "kind": "a12_window", "entity": name, "mass": 0.0,
        "frame": {"origin_world": [float(v) for v in p0], "x_world": [float(v) for v in R0[:, 0]],
                  "y_world": [float(v) for v in R0[:, 1]]},
        "sill_z": zs, "z_meet": z_m, "open_w": d["open_w"], "sash_h": H,
        "sash": {"axis_world": [0.0, 0.0, 1.0], "start_q": d["start_q"], "travel": d["travel"],
                 "origin_q0_world": W((0.0, y_in, zs)), "inner_face_y": y_in, "outer_face_y": y_out,
                 "meet_top_mid_q0_world": W((0.0, y_in + st / 2, z_m)), "lifts_q0_world": [W((-lx, -ld, br - 0.039)),
                                                                                         W((lx, -ld, br - 0.039))],
                 "mass": ms, "balance_k": k, "springref": sref, "friction": d["sash_friction"]},
        "lock": {"axis_world": [0.0, 0.0, 1.0], "pivot_q0_world": W(L["pivot"]), "range": [0.0, math.pi],
                 "start_q": d["start_lock"], "knob_local": [-hl, 0.0, 0.012], "blade_local": [0.0, -bl, (bz0 + bz1) / 2],
                 "friction": d["lock_friction"]},
        "keeper": {"lip_world_lo": W((-kx, ky0, lz0)), "lip_world_hi": W((kx, ky1, lz1))},
        "params": dict(d),
        "refs": ["sash 1-3/8 in standard thickness [V-cit]", "cam sash locks rotate 180 deg [V-cit]",
                 "ADA 2010 309.4 22.2 N ceiling for operable parts [V]",
                 "masses, friction, sizes: estimates (a12_window.py docstring)"],
    }
    small = {"kind": "fixture_part", "mass": 0.0}
    hook = QHook({f"{name}_sash_q": f"{name}_sash_slide", f"{name}_lock_q": f"{name}_lock_hinge"})
    return ObjectParts(name=name, worldbody=xml,
                       entities={name: [name], f"{name}_sash": [f"{name}_sash"], f"{name}_lock": [f"{name}_lock"]},
                       object_frames={f"{name}_sash": f"{name}_sash", f"{name}_lock": f"{name}_lock"},
                       constants={name: const, f"{name}_sash": dict(small), f"{name}_lock": dict(small)},
                       hooks=[hook],
                       init_qpos={f"{name}_sash_slide": [d["start_q"]], f"{name}_lock_hinge": [d["start_lock"]]})
