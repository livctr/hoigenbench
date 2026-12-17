"""Two-piece toilet with a hinged seat and lid and a trip-lever flush handle (ADL-045
toilet_flush). New file; scene.py discovers it. Unique type name `a9_toilet`. No existing builder changes.

    - name: toilet
      type: a9_toilet
      pos: [0.0, 0.62, 0.0]          # on the floor: the seat hinge's midpoint above this point
      yaw_deg: 0
      params: {}

Frame: origin on the floor under the middle of the seat hinge axis, x to the right (seen by the person in front), y
toward the wall / tank, z up; the bowl extends toward -y. One static body (bowl + tank: furniture-like, no joint) with
three moving children on real hinges:
  * SEAT (`<name>_seat`, logged): hinge about -x at the back of the bowl (+q lifts the front); range [0, seat_up]; it
    starts UP, resting on its stop past vertical (gravity keeps it there); a soft-close rotary damper (joint damping)
    lowers it slowly when let go; down it rests on the rim.
  * LID (`<name>_lid`, logged): the same about a parallel axis 20 mm higher and 25 mm further back; starts up; down it
    lies on the seat (seat and lid are sibling bodies, so they collide: the lid cannot be lowered under the seat).
  * FLUSH LEVER (`<name>_lever`, logged): a trip lever on the tank's front face, right (default); hinge about +y (out of the face),
    +q = the handle pressed down; an MJCF joint spring with a preload holds it on its rest stop and returns it.
The flush itself (water) is NOT simulated: the task scores the lever pressed and released (text.md says so).
Obs extras (QHook, read only): `<name>_seat_q`, `<name>_lid_q`, `<name>_lever_q` (rad). Constants: hinge axes / pivots
(world), q ranges, `seat_up`, `lid_up`, `lever_stroke`, `lever_tip_local`, the parts' sizes.

Numbers (labels: [V] read on the source, [V-cit] seen in a secondary source / search summary, [D] derived,
[E] estimate, [C] chosen):
  bowl rim 0.38 m above the floor (the standard 15 in height; "comfort height" 17-19 in) [V-cit]; round bowl, 0.42 m
    from the seat hinge to the front (round bowls 16.5 in from the seat bolts) [V-cit]; seat 0.36 m wide [E]
  tank 0.50 x 0.20 m, top 0.84 m [E: tall two-piece tanks 0.75-0.85 m]; lever on the tank front RIGHT (a right-hand
    trip lever, a real variant; text.md adaptation) at 0.80 m, its hub at the corner (x 0.215) so the raised lid clears it,
    70 mm handle [E]
  seat 1.5 kg, lid 1.0 kg [E: plastic / wood seats 1-3 kg]; up stops 94 / 102 deg (past vertical: a raised seat stays
    up; 10 deg apart so the raised lid clears the raised seat) [E]; soft-close damping 4 / 3 N m s/rad [C: lowers from vertical in ~3 s, the "slow close" of soft-close seats
    (3-5 s) [V-cit, product listings]]
  lever: stroke 45 deg [E]; spring 0.36 N m/rad with a 0.07 N m preload: ~1 N at the handle tip to start, ~5 N at full
    stroke [E: a trip lever lifting a flapper chain; ADA 309.4 caps operable parts at 22.2 N (a ceiling) [V]]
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
CERAMIC_RGBA = "0.95 0.95 0.94 1"
SEAT_RGBA = "0.90 0.90 0.92 1"
METAL_RGBA = "0.70 0.71 0.73 1"
STOP_SOLREF = "0.005 1"

TOILET_DEFAULTS: dict[str, Any] = {
    "rim_z": 0.38, "bowl_len": 0.42, "bowl_w": 0.36, "seat_t": 0.022, "lid_t": 0.020, "ring_w": 0.06,
    "tank": [0.50, 0.20, 0.84], "tank_y0": 0.12,
    "seat_mass": 1.5, "lid_mass": 1.0, "seat_up_deg": 94.0, "lid_up_deg": 102.0, "lid_dy": 0.025, "lid_dz": 0.02,
    "seat_damping": 4.0, "lid_damping": 3.0, "hinge_friction": 0.05,
    "lever_x": 0.215, "lever_z": 0.80, "lever_len": 0.07, "lever_stroke_deg": 45.0,
    "lever_k": 0.36, "lever_preload": 0.07, "lever_damping": 0.01, "lever_mass": 0.03, "lever_armature": 2e-4,
}


class QHook(Hook):
    """Reports hinge angles (obs extras, rad). Applies no force."""

    def __init__(self, keys: dict[str, str]):
        self.keys = keys
        self.adr: dict[str, int] = {}

    def bind(self, model, data) -> None:
        import mujoco
        for k, j in self.keys.items():
            self.adr[k] = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])

    def extra(self, model, data) -> dict[str, Any]:
        return {k: float(data.qpos[a]) for k, a in self.adr.items()}


def _box(name, c, h, rgba, contact, mass=None) -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{rgba}" {contact}{m}/>'


def _rotz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


@register("a9_toilet")
def build_a9_toilet(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**TOILET_DEFAULTS, **(params or {})}
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    R0 = _rotz(q0)
    rz, L, hw, rw = d["rim_z"], d["bowl_len"], d["bowl_w"] / 2, d["ring_w"]
    tw, td, th = d["tank"]
    ty0 = d["tank_y0"]
    # static: the bowl (a solid block whose top is the rim; the seat rests on it), a hinge deck, the tank
    base = [
        _box(f"{name}_bowl", (0, -L / 2 - 0.01, rz / 2), (hw - 0.01, L / 2, rz / 2), CERAMIC_RGBA, FIX_CONTACT),
        _box(f"{name}_deck", (0, ty0 / 2 - 0.01, rz / 2), (0.12, ty0 / 2 + 0.01, rz / 2), CERAMIC_RGBA, FIX_CONTACT),
        _box(f"{name}_tank", (0, ty0 + td / 2, (rz + th) / 2), (tw / 2, td / 2, (th - rz) / 2), CERAMIC_RGBA, FIX_CONTACT),
    ]
    # seat (hinge at the back of the ring, its top face's height when down = rim + seat_t)
    st, lt = d["seat_t"], d["lid_t"]
    zs = rz + st
    seat_geoms = [
        _box(f"{name}_seat_front", (0, -L + rw / 2, -st / 2), (hw, rw / 2, st / 2), SEAT_RGBA, PROP_CONTACT),
        _box(f"{name}_seat_back", (0, -0.04, -st / 2), (hw - 0.02, 0.03, st / 2), SEAT_RGBA, PROP_CONTACT),
        _box(f"{name}_seat_l", (-hw + rw / 2, -L / 2 - 0.01, -st / 2), (rw / 2, L / 2 - rw - 0.01, st / 2), SEAT_RGBA,
             PROP_CONTACT),
        _box(f"{name}_seat_r", (hw - rw / 2, -L / 2 - 0.01, -st / 2), (rw / 2, L / 2 - rw - 0.01, st / 2), SEAT_RGBA,
             PROP_CONTACT),
    ]
    ms = d["seat_mass"]
    seat_geoms = [g.replace("/>", f' mass="{f(ms / 4)}"/>') for g in seat_geoms]
    su, lu = math.radians(d["seat_up_deg"]), math.radians(d["lid_up_deg"])
    hf = d["hinge_friction"]
    seat_xml = (f'<body name="{name}_seat" pos="0 0 {f(zs)}">'
                f'<joint name="{name}_seat_hinge" type="hinge" axis="-1 0 0" range="0 {f(su)}" limited="true" '
                f'damping="{f(d["seat_damping"])}" frictionloss="{f(hf)}" solreflimit="{STOP_SOLREF}"/>'
                + "".join(seat_geoms) + "</body>")
    # lid: hinge 15 mm higher, 10 mm back; down it lies on the seat
    zl, yl = zs + d["lid_dz"], d["lid_dy"]
    # opt-in: extra front overhang of the lid beyond the default plate (0 = the old lid, XML unchanged)
    lfo = float(d.get("lid_front_extra", 0.0))
    # opt-in: a sourced lid. None of these keys set = the old lid, XML unchanged.
    #   lid_front_overhang (m): the lid's front past the ring's front (replaces the default 0.005 + lid_front_extra)
    #   lid_gap (m): lid underside above the ring's top (default 0.001)
    #   lid_bumper {h, len, w, back, x}: two bumpers under the lid (h high, centred `back` behind the lid's front, x = +-x)
    #   lid_nose_t (m): thickness at the front; the top face tapers from lid_t at the hinge end to this (base slab + wedge)
    #   lid_tab {x, proud, len, t}: a lift tab on the front edge, centred at x (+ = the person's right), rigid part of the lid
    lid_new = any(k in d for k in ("lid_front_overhang", "lid_gap", "lid_bumper", "lid_nose_t", "lid_tab"))
    lid_extra_const: dict[str, Any] = {}
    if not lid_new:
        lid_xml = (f'<body name="{name}_lid" pos="0 {f(yl)} {f(zl)}">'
                   f'<joint name="{name}_lid_hinge" type="hinge" axis="-1 0 0" range="0 {f(lu)}" limited="true" '
                   f'damping="{f(d["lid_damping"])}" frictionloss="{f(hf)}" solreflimit="{STOP_SOLREF}"/>'
                   + _box(f"{name}_lid_plate", (0, -L / 2 - yl / 2 - 0.005 - lfo / 2, -d["lid_dz"] + 0.001 + lt / 2),
                          (hw + 0.005, L / 2 + yl / 2 + lfo / 2, lt / 2), SEAT_RGBA, PROP_CONTACT, mass=d["lid_mass"])
                   + "</body>")
        lid_front_local = [0.0, -L - 0.005 - yl - lfo, -d["lid_dz"] + 0.001 + lt / 2]
    else:
        ov = float(d["lid_front_overhang"]) if "lid_front_overhang" in d else 0.005 + lfo
        gap = float(d.get("lid_gap", 0.001))
        nt = float(d.get("lid_nose_t", lt))
        y_f, y_r = -L - yl - ov, -0.005                     # lid body frame: front and rear edges of the plate
        zb = -d["lid_dz"] + gap                             # the underside
        hwl, Lp = hw + 0.005, y_r - y_f
        lg = [_box(f"{name}_lid_plate", (0, (y_f + y_r) / 2, zb + nt / 2), (hwl, Lp / 2, nt / 2), SEAT_RGBA,
                   PROP_CONTACT, mass=d["lid_mass"])]       # the whole lid mass on the base slab: COM mid-length as before
        if lt - nt > 1e-6:
            # the taper: a pitched box whose top face runs from lid_t (hinge end) to lid_nose_t (front); massless
            tb = lt - nt
            al = math.atan2(tb, Lp)
            c = np.array([(y_f + y_r) / 2, zb + (lt + nt) / 2]) - tb / 2 * np.array([-math.sin(al), math.cos(al)])
            lg.append(f'<geom name="{name}_lid_taper" type="box" pos="0 {f(c[0])} {f(c[1])}" '
                      f'quat="{f(math.cos(al / 2))} {f(math.sin(al / 2))} 0 0" '
                      f'size="{f(hwl)} {f(Lp / 2 / math.cos(al) - 0.0002)} {f(tb / 2)}" rgba="{SEAT_RGBA}" {PROP_CONTACT} '
                      f'mass="0"/>')
        bp = d.get("lid_bumper")
        if bp:
            bh, bl, bw = float(bp["h"]), float(bp["len"]), float(bp["w"])
            for sgn, tag in ((-1, "l"), (1, "r")):
                lg.append(_box(f"{name}_lid_bumper_{tag}", (sgn * float(bp["x"]), y_f + float(bp["back"]), zb - bh / 2),
                               (bw / 2, bl / 2, bh / 2), "0.75 0.75 0.78 1", PROP_CONTACT, mass=0.0))
        tp = d.get("lid_tab")
        if tp:
            tt = float(tp.get("t", nt))
            tx, tpr, tl = float(tp["x"]), float(tp["proud"]), float(tp["len"])
            lg.append(_box(f"{name}_lid_tab", (tx, y_f - tpr / 2, zb + tt / 2), (tl / 2, tpr / 2, tt / 2), SEAT_RGBA,
                           PROP_CONTACT, mass=0.0))
            lid_extra_const["tab"] = {"centre_local": [tx, y_f - tpr / 2, zb + tt / 2], "half": [tl / 2, tpr / 2, tt / 2],
                                      "under_local": [tx, y_f - tpr / 2, zb]}
        lid_extra_const.update({"front_overhang": ov, "gap": gap, "nose_t": nt})
        lid_xml = (f'<body name="{name}_lid" pos="0 {f(yl)} {f(zl)}">'
                   f'<joint name="{name}_lid_hinge" type="hinge" axis="-1 0 0" range="0 {f(lu)}" limited="true" '
                   f'damping="{f(d["lid_damping"])}" frictionloss="{f(hf)}" solreflimit="{STOP_SOLREF}"/>'
                   + "".join(lg) + "</body>")
        lid_front_local = [0.0, y_f, zb + nt / 2]
    # flush lever on the tank's front face (y = ty0), left: hinge about +y, the handle along +x
    ll, sk = d["lever_len"], math.radians(d["lever_stroke_deg"])
    k, pre = d["lever_k"], d["lever_preload"]
    lx, lzz = d["lever_x"], d["lever_z"]
    lev_xml = (f'<body name="{name}_lever" pos="{fv((lx, ty0 - 0.004, lzz))}">'
               f'<joint name="{name}_lever_hinge" type="hinge" axis="0 1 0" range="0 {f(sk)}" limited="true" '
               f'stiffness="{f(k)}" springref="{f(-pre / k)}" damping="{f(d["lever_damping"])}" '
               f'armature="{d["lever_armature"]:.3g}" '
               f'solreflimit="{STOP_SOLREF}"/>'
               f'<geom name="{name}_lever_hub" type="cylinder" fromto="0 0 0 0 -0.012 0" size="0.012" rgba="{METAL_RGBA}" '
               f'{PROP_CONTACT} mass="{f(d["lever_mass"] * 0.4)}"/>'
               + _box(f"{name}_lever_arm", (ll / 2, -0.016, 0), (ll / 2, 0.005, 0.006), METAL_RGBA, PROP_CONTACT,
                      mass=d["lever_mass"] * 0.6)
               + "</body>")
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">' + "".join(base) + seat_xml + lid_xml + lev_xml
           + "</body>")
    ax_w = R0 @ np.array([-1.0, 0, 0])
    const = {
        "kind": "a9_toilet", "entity": name, "mass": 0.0,
        "rim_z": rz, "bowl": {"len": L, "width": 2 * hw}, "tank": {"size": [tw, td, th], "y0": ty0},
        "seat": {"axis_world": [float(v) for v in ax_w], "pivot_world": [float(v) for v in p0 + R0 @ [0, 0, zs]],
                 "up_rad": su, "range": [0.0, su], "front_local": [0.0, -L + rw / 2, -st / 2]},
        "lid": {"axis_world": [float(v) for v in ax_w], "pivot_world": [float(v) for v in p0 + R0 @ [0, yl, zl]],
                "up_rad": lu, "range": [0.0, lu], "front_local": lid_front_local, **lid_extra_const},
        "lever": {"axis_world": [float(v) for v in R0 @ [0, 1.0, 0]],
                  "pivot_world": [float(v) for v in p0 + R0 @ [lx, ty0 - 0.004, lzz]],
                  "stroke_rad": sk, "tip_local": [ll, -0.016, 0.0], "k": k, "preload": pre},
        "params": dict(d),
        "refs": ["standard toilet rim height 15 in; round bowl 16.5 in from the seat bolts [V-cit]",
                 "soft-close seats lower in 3-5 s [V-cit, product listings]", "ADA 309.4 22.2 N ceiling [V]",
                 "masses, tank, lever: estimates (a9_toilet.py docstring)"],
    }
    small = {"kind": "fixture_part", "mass": 0.0}
    hook = QHook({f"{name}_seat_q": f"{name}_seat_hinge", f"{name}_lid_q": f"{name}_lid_hinge",
                  f"{name}_lever_q": f"{name}_lever_hinge"})
    return ObjectParts(name=name, worldbody=xml,
                       entities={name: [name], f"{name}_seat": [f"{name}_seat"], f"{name}_lid": [f"{name}_lid"],
                                 f"{name}_lever": [f"{name}_lever"]},
                       object_frames={f"{name}_seat": f"{name}_seat", f"{name}_lid": f"{name}_lid",
                                      f"{name}_lever": f"{name}_lever"},
                       constants={name: const, f"{name}_seat": dict(small), f"{name}_lid": dict(small),
                                  f"{name}_lever": dict(small)},
                       hooks=[hook],
                       init_qpos={f"{name}_seat_hinge": [su], f"{name}_lid_hinge": [lu]})
