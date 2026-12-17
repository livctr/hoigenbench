"""`wall_panel` and `gfci_outlet`: a side wall beside the seated person and a GFCI receptacle on it with a latching
Reset button and a Test button (ADL-085 "Reset a tripped GFCI outlet", task tasks/reset_gfci;
the wall is a side wall reusable for 006 / 087 / 059 / 063).

wall_panel (static, furniture-like; task.yaml `pos` = the wall FACE's point on the floor under its middle)
  A vertical slab whose face is the plane x = pos.x facing -x (toward a seated person at x ~ 0), size [length along y,
  height] = [1.8, 2.2] m, 0.12 m thick (params). 0.45 m from the seat's centre line: ADA 2010 604.2 puts a water
  closet's centre line 16-18 in (0.405-0.455 m) from its side wall (V); a seated reach map
  shows the palm reaches this plane arm-only over 0.70-1.30 m height. Contact like furniture (contype 1).
  Constants: kind "wall", face_x, normal [-1, 0, 0], y_range, height. Entity `<name>`.

gfci_outlet (static plate + two buttons on slide joints; task.yaml `pos` = the outlet's centre ON the wall face,
  `params.face: -x` = it faces -x)
  * plate: a decorator wall plate 70 x 115 mm (2.75 x 4.5 in, the standard one-gang decorator plate, V-cit), 6 mm
    proud of the wall, and the receptacle face 33 x 67 mm (the decorator opening, V-cit) 3 mm further out;
  * Test (upper) and Reset (lower) buttons between the two outlets: 22 x 9 mm caps (estimate) on slide joints along
    the wall normal; q = depression (m, into the wall), 0 = the button's rest position when TRIPPED;
  * Reset, tripped: stands 3.5 mm out of the face (estimate: a tripped Reset button visibly protrudes); travel to the
    latch 3.0 mm; force rising linearly from F0 = 3 N to F_latch = 15 N at the latch (CHOSEN, anchored by US 10,950,989 B1's
    12.1 N overtravel spring, U; no manufacturer or UL 943
    number for the reset force was found; guidance is "press hard until it clicks", Family Handyman / Leviton
    instruction sheets, V; 15 N lies below ADA 2010 309.4's 22.2 N ceiling for operable parts, V, and ~8x a remote's
    key); at q >= 2.9 mm held 4 ms it LATCHES (the click): from then on its rest position is q_held = 2.7 mm (0.8 mm
    proud: a reset GFCI's buttons sit nearly flush), held there by the catch (a stiff spring pushing it in below q_held)
    and pushed back out to it by a 2 N spring when pressed further, bottom-out at 3.5 mm;
  * Test: 1.5 mm proud, F0 2 N -> 8 N at 1.2 mm (chosen); pressing it past 1.2 mm while latched TRIPS the outlet (the
    Reset button returns to its tripped rest, 3.5 mm proud);
  * the outlet is "powered" while latched (the green indicator of most GFCIs; no current is modelled).
  Damping 25 N s/m with 50 g of armature on the 3.5 mm travel (chosen: near critical for the 4 kN/m curve, so a pressed
  button does not overshoot into the latch; a 2 g cap alone would be explicit-spring unstable at dt 2 ms).
  The springs and the catch are the buttons' own forces (a FixtureHook-like hook setting the joints' spring references
  from the buttons' own positions, remote.RemoteHook's pattern); nothing else moves; the latch state is internal.
  Logged extra: <name>_reset_depth, <name>_test_depth (m), <name>_latched (0/1), <name>_powered (0/1), <name>_resets
  (latches so far), <name>_trips (test trips so far). Entities: <name> (plate), <name>_reset, <name>_test.
  Constants: kind "gfci_outlet", entity, parts, normal (world, out of the wall), centre (world, on the face),
  reset {entity, joint, centre_world (cap centre at q = 0), travel, q_latch, q_held, F0, F_latch, proud_tripped,
  proud_latched}, test {...}, plate {width, height, proud}, start_tripped.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

FURN = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
PROP = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
        'conaffinity="17" group="0"')

WALL_DEFAULTS = {"length": 1.8, "height": 2.2, "thickness": 0.12, "rgba": (0.90, 0.89, 0.86, 1.0)}
GFCI_DEFAULTS: dict[str, Any] = {
    "plate_w": 0.070, "plate_h": 0.115, "plate_proud": 0.006, "face_w": 0.033, "face_h": 0.067, "face_proud": 0.003,
    "btn_w": 0.022, "btn_h": 0.009, "btn_gap": 0.004,
    "reset_proud": 0.0035, "reset_q_latch": 0.0029, "reset_travel": 0.0035, "reset_q_held": 0.0027,
    "reset_F0": 3.0, "reset_F_latch": 15.0, "latched_F0": 2.0, "catch_k": 20000.0,
    "test_proud": 0.0015, "test_travel": 0.0015, "test_q_trip": 0.0012, "test_F0": 2.0, "test_F_trip": 8.0,
    "btn_mass": 0.002, "btn_armature": 0.05, "btn_damping": 25.0, "latch_hold_s": 0.004, "start_tripped": True,
    "rgba": (0.95, 0.95, 0.93, 1.0), "rgba_reset": (0.85, 0.15, 0.12, 1.0), "rgba_test": (0.15, 0.15, 0.15, 1.0),
}


def _face_rot(face: str) -> np.ndarray:
    """Columns: local x (horizontal along the wall), local y (up), local z (out of the wall) in world coordinates."""
    if face == "-x":
        return np.column_stack([[0, -1.0, 0], [0, 0, 1.0], [-1.0, 0, 0]])
    if face == "+x":
        return np.column_stack([[0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0]])
    if face == "+y":
        return np.column_stack([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
    if face == "-y":
        return np.column_stack([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    raise ValueError(f"face must be -x | +x | -y | +y, not {face!r}")


def _mat_quat(R) -> np.ndarray:
    from .fixtures import _mat_quat as mq
    return mq(R)


@register("wall_panel")
def build_wall_panel(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**WALL_DEFAULTS, **(params or {})}
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    L, H, t = float(p["length"]), float(p["height"]), float(p["thickness"])
    c = pos + np.array([t / 2, 0.0, H / 2])
    xml = (f'<body name="{name}" pos="{fv(c)}">\n  <geom name="{name}_slab" type="box" size="{f(t / 2)} {f(L / 2)} '
           f'{f(H / 2)}" {FURN} rgba="{fv(p["rgba"])}"/>\n</body>')
    const = {name: {"entity": name, "kind": "wall", "face_x": float(pos[0]), "normal": [-1.0, 0.0, 0.0],
                    "y_range": [float(pos[1] - L / 2), float(pos[1] + L / 2)], "height": H, "thickness": t}}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, constants=const)


def reset_force(q: float, latched: bool, d: dict) -> float:
    """Force (N, > 0 pushes the Reset button out) at depression q."""
    if not latched:
        k = (d["reset_F_latch"] - d["reset_F0"]) / d["reset_q_latch"]
        return d["reset_F0"] + k * q
    qh = d["reset_q_held"]
    if q < qh:                                    # the catch holds it in
        return -d["catch_k"] * (qh - q)
    return d["latched_F0"] + 2000.0 * (q - qh)


def test_force(q: float, d: dict) -> float:
    k = (d["test_F_trip"] - d["test_F0"]) / d["test_q_trip"]
    return d["test_F0"] + k * q


class GFCIHook(Hook):
    """The buttons' spring curves and the latch (internal state from the buttons' own positions only)."""
    K = 4000.0                                    # the joints' linear stiffness through which the curves are applied

    def __init__(self, name: str, d: dict):
        self.name, self.d = name, d
        self.start_tripped = bool(d["start_tripped"])

    def bind(self, model, data) -> None:
        import mujoco
        jr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_reset_slide")
        jt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_test_slide")
        self.qr, self.qt = int(model.jnt_qposadr[jr]), int(model.jnt_qposadr[jt])
        self.dt = float(model.opt.timestep)

    def _springs(self, model, data) -> None:
        qr, qt = float(data.qpos[self.qr]), float(data.qpos[self.qt])
        model.qpos_spring[self.qr] = qr - reset_force(qr, self.latched, self.d) / self.K
        model.qpos_spring[self.qt] = qt - test_force(qt, self.d) / self.K

    def reset(self, model, data) -> None:
        self.latched = not self.start_tripped
        self.t_deep = 0.0
        self.resets = 0
        self.trips = 0
        if self.latched:
            data.qpos[self.qr] = self.d["reset_q_held"]
        self._springs(model, data)

    def before_step(self, model, data) -> None:
        self._springs(model, data)

    def after_step(self, model, data) -> None:
        qr, qt = float(data.qpos[self.qr]), float(data.qpos[self.qt])
        if not self.latched:
            self.t_deep = self.t_deep + self.dt if qr >= self.d["reset_q_latch"] else 0.0
            if self.t_deep >= self.d["latch_hold_s"]:
                self.latched = True
                self.resets += 1
                self.t_deep = 0.0
        elif qt >= self.d["test_q_trip"]:
            self.latched = False
            self.trips += 1

    def extra(self, model, data) -> dict[str, Any]:
        n = self.name
        return {f"{n}_reset_depth": float(data.qpos[self.qr]), f"{n}_test_depth": float(data.qpos[self.qt]),
                f"{n}_latched": float(self.latched), f"{n}_powered": float(self.latched),
                f"{n}_resets": float(self.resets), f"{n}_trips": float(self.trips)}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"latched": bool(self.latched), "t_deep": float(self.t_deep), "resets": int(self.resets),
                "trips": int(self.trips)}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self.latched = bool(state.get("latched", False))
        self.t_deep = float(state.get("t_deep", 0.0))
        self.resets = int(state.get("resets", 0))
        self.trips = int(state.get("trips", 0))
        self._springs(model, data)


@register("gfci_outlet")
def build_gfci_outlet(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**GFCI_DEFAULTS, **(params or {})}
    d = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in p.items()}
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    R = _face_rot(str(p.get("face", "-x")))
    q = _mat_quat(R)
    pp, fp = d["plate_proud"], d["face_proud"]
    A = f'{FURN} rgba="{fv(d["rgba"])}"'
    face_z = pp + fp
    bw, bh, gap = d["btn_w"], d["btn_h"], d["btn_gap"]
    yr, yt = -(gap / 2 + bh / 2), gap / 2 + bh / 2           # Reset below the centre, Test above
    K = GFCIHook.K
    g = [f'<geom name="{name}_plate" type="box" size="{f(d["plate_w"] / 2)} {f(d["plate_h"] / 2)} {f(pp / 2)}" '
         f'pos="0 0 {f(pp / 2)}" {A}/>',
         # the receptacle face around the buttons: four strips leaving the button window open
         f'<geom name="{name}_face_top" type="box" size="{f(d["face_w"] / 2)} {f((d["face_h"] / 2 - gap / 2 - bh - 0.001) / 2)} '
         f'{f(fp / 2)}" pos="0 {f((d["face_h"] / 2 + gap / 2 + bh + 0.001) / 2)} {f(pp + fp / 2)}" {A}/>',
         f'<geom name="{name}_face_bot" type="box" size="{f(d["face_w"] / 2)} {f((d["face_h"] / 2 - gap / 2 - bh - 0.001) / 2)} '
         f'{f(fp / 2)}" pos="0 {f(-(d["face_h"] / 2 + gap / 2 + bh + 0.001) / 2)} {f(pp + fp / 2)}" {A}/>',
         f'<geom name="{name}_face_l" type="box" size="{f((d["face_w"] / 2 - bw / 2 - 0.001) / 2)} '
         f'{f(gap / 2 + bh + 0.001)} {f(fp / 2)}" pos="{f(-(d["face_w"] / 2 + bw / 2 + 0.001) / 2)} 0 {f(pp + fp / 2)}" {A}/>',
         f'<geom name="{name}_face_r" type="box" size="{f((d["face_w"] / 2 - bw / 2 - 0.001) / 2)} '
         f'{f(gap / 2 + bh + 0.001)} {f(fp / 2)}" pos="{f((d["face_w"] / 2 + bw / 2 + 0.001) / 2)} 0 {f(pp + fp / 2)}" {A}/>']
    bodies = []
    for kind, y, proud, travel, F0, rgba in (("reset", yr, d["reset_proud"], d["reset_travel"], d["reset_F0"],
                                               d["rgba_reset"]),
                                              ("test", yt, d["test_proud"], d["test_travel"], d["test_F0"],
                                               d["rgba_test"])):
        hl = 0.5 * (proud + fp + 0.002)                     # cap half length: from 2 mm inside the face to its top
        top = face_z + proud
        bodies.append(
            f'<body name="{name}_{kind}" pos="0 {f(y)} {f(top)}">\n'
            f'    <joint name="{name}_{kind}_slide" type="slide" axis="0 0 -1" range="0 {f(travel)}" limited="true" '
            f'stiffness="{f(K)}" springref="{f(-F0 / K)}" damping="{f(d["btn_damping"])}" armature="{f(d["btn_armature"])}" '
            f'solreflimit="0.004 1" solimplimit="0.95 0.99 0.0002"/>\n'
            f'    <inertial pos="0 0 {f(-hl)}" mass="{f(d["btn_mass"])}" diaginertia="1e-8 1e-8 1e-8"/>\n'
            f'    <geom name="{name}_{kind}_cap" type="box" size="{f(bw / 2)} {f(bh / 2)} {f(hl)}" pos="0 0 {f(-hl)}" '
            f'{PROP} rgba="{fv(rgba)}"/>\n  </body>')
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(q)}">\n  ' + "\n  ".join(g) + "\n  " + "\n  ".join(bodies)
           + "\n</body>")
    n_out = R[:, 2]
    to_w = lambda v: (pos + R @ np.asarray(v, float)).round(6).tolist()
    const = {name: {
        "entity": name, "kind": "gfci_outlet", "parts": [f"{name}_reset", f"{name}_test"],
        "normal": n_out.round(6).tolist(), "centre": pos.round(6).tolist(), "up": R[:, 1].round(6).tolist(),
        "plate": {"width": d["plate_w"], "height": d["plate_h"], "proud": pp + fp},
        "reset": {"entity": f"{name}_reset", "joint": f"{name}_reset_slide", "centre_world": to_w([0, yr, face_z + d["reset_proud"]]),
                  "travel": d["reset_travel"], "q_latch": d["reset_q_latch"], "q_held": d["reset_q_held"],
                  "F0": d["reset_F0"], "F_latch": d["reset_F_latch"], "proud_tripped": d["reset_proud"],
                  "proud_latched": round(d["reset_proud"] - d["reset_q_held"], 6), "width": bw, "height": bh},
        "test": {"entity": f"{name}_test", "joint": f"{name}_test_slide", "centre_world": to_w([0, yt, face_z + d["test_proud"]]),
                 "travel": d["test_travel"], "q_trip": d["test_q_trip"], "F0": d["test_F0"], "F_trip": d["test_F_trip"],
                 "width": bw, "height": bh},
        "start_tripped": bool(d["start_tripped"]),
        "aabb_local": [[-d["plate_w"] / 2, -d["plate_h"] / 2, 0.0], [d["plate_w"] / 2, d["plate_h"] / 2, face_z + 0.004]],
    }}
    # the outlet body is static (welded to the world), so MuJoCo's parent-child filter does not apply to its buttons:
    # exclude the button-plate pairs explicitly (the buttons move inside their window; the joint range is the stop)
    contact = "\n".join(f'<exclude body1="{name}" body2="{name}_{k}"/>' for k in ("reset", "test"))
    return ObjectParts(name=name, worldbody=xml, contact=contact,
                       entities={name: [name], f"{name}_reset": [f"{name}_reset"], f"{name}_test": [f"{name}_test"]},
                       object_frames={name: name}, constants=const, hooks=[GFCIHook(name, d)])
