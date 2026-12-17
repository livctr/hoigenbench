"""fridge_note (ADL-080) objects: `a19_click_pen` (a retractable ballpoint pen with a push-push click) and
`a19_sticky_note` (the pad's top sheet: a 0.45 g note held by a declared adhesive strip). 2026-11-22.

**a19_click_pen** (object / entity `pen`; frame = the barrel's centre, +x = the tip end, z = up when it lies on the
table with its clip on top). Barrel 140 x 10 mm (params length / diameter), total mass 10 g (estimate: a plastic
retractable ballpoint 8-12 g), a pocket clip on top near the back (it also keeps the round barrel from rolling, as real
clips do). The front tapers to a 1.6 mm nose (a cone stand-in: two cylinders). Two child parts on slides:
  * plunger (`<name>_plunger`, slide along +x = into the barrel, q = depression, range [0, stroke]): the button at the
    back end, 3 mm radius, 8 mm proud at rest. Its return spring is a force-travel curve (as remote.py's dome:
    the hook sets the joint's spring reference each step so the passive spring force equals F(q)):
        q:  0 ............ 0.75 stroke ........ 0.85 stroke ......... stroke (bottom-out stop)
        F:  F0 1.0 N  ->  click_N 4.0 N (peak) -> 0.6 click_N (the click) -> 0.9 click_N
    click_N 4.0 N: estimate (no measured value found for ballpoint plungers, R8-2 search 02:10; a thumb press of a
    few N, 4x a rubber key's 1.8 N in remote.py; source/rubric.md lists it as an estimate). stroke 4 mm (chosen).
  * tip (`<name>_tip`, slide along +x, q = extension, range [0, tip_out = 1.5 mm]): the refill's ball, a 0.5 mm
    sphere; retracted it sits 0.3 mm inside the nose, out it stands 1.2 mm proud and its outer point is at
    tip_local = [length / 2, 0, 0] (the rubric's writing point). The latch is the push-push cam (the shared M1 detent
    law): a press past TOGGLE_FRAC of the stroke flips the latch once; it re-arms only after the
    plunger came back above REARM_FRAC (the cam has to rotate on). The latched state sets the tip slide's spring
    reference so the spring holds the tip against its out stop (open) or its in stop (closed) with LATCH_N = 10 N
    (chosen: well above a 1-3 N writing force; a real cam is rigid). Like RemoteHook, ClickPenHook reads only the
    pen's own two joints and writes only their spring references (no qpos / qvel / qfrc / xfrc): an object
    mechanism. The latch flips only when a contact force has pushed the plunger down: nothing is timed.
  Numerics (chosen): armature 0.02 kg on both slides (explicit-spring stability for gram parts, as remote.py),
  damping 1 N s/m. Bitmasks contype 16 / conaffinity 17 (remote.py's: the body, the table, other props).
  Logged extra: `pen_tip` (m, the tip's extension), `pen_plunger` (m, the plunger's depression), `pen_open` (0/1),
  `pen_clicks` (latch flips so far). Names follow the object name (`<name>_tip` ...); the rubric reads `pen_tip`.

**a19_sticky_note** (object `note`, entities `note` = the sheet and its patch): a Post-it 3 x 3 in sheet, 76 x 76 mm,
0.45 g (derived: 76 x 76 mm x 78 g/m2 copy paper = 0.45 g). Frame: the sheet's centre, z = the front (writing)
face's normal, +y toward the adhesive edge (the pad's frame axes). The collider is a 1 mm card (light-part numerics:
a5_juice's light-part check passes a 1 mm card note at sim_dt 2 ms; the real sheet is 0.1 mm; the front face is 0.5 mm
above the frame origin), with a5_juice's light-part contact (solimp 0.999 0.9999, priority 2). It is rigid: it cannot
curl, so a peel is a lift of the free (lower) edge about the strip.
  ADHESIVE STRIP = the adhesive-material model (audit adhesion_verdict): a child body `<name>_patch` holding 10 small
  spheres (r = t / 2, 2 rows of 5) over the back of the top `adhesive_strip` = 15 mm (a Post-it strip), with a constant-bias adhesion
  actuator (gainprm 0, biasprm "s 0 0": not in the policy's action vector, independent of ctrl). The patch spheres have
  contype 0 / conaffinity ADHESIVE_BIT (1024) and meets ONLY geoms whose contype carries that bit: the pad's block and
  the door's board, opted in with params adhesive_substrate: true (grasp_object / a4_static; never the body, the pen or
  the table; explicit pairs between two objects are couplings for the audit). margin 0, gap 1 mm (as e6_yogurt: MuJoCo 4.0.1 pushes only on penetration and
  adheres within the gap): a strip lifted > 1 mm is peeled; it sticks again only when pressed back within 1 mm.
  Strength (derived, not tuned): repositionable-note adhesion P = 24-28 gf/cm in a 90 deg peel (US 7,718,241 B2,
  "Multi-functional stack of repositionable sheets", Post-it Notes); cross-check 0.18 N/cm 180 deg peel for 3M's
  ScotchPad 802 pad on the Post-it repositionable adhesive (3M technical data sheet, ASTM D3330). P = 25 N/m. As
  e6_yogurt's rigid strips: a rigid sheet lifted at its free edge turns about the strip's far (top) edge, so a 90 deg
  peel force F = P b (b = A / w: the strip's bond area over the sheet's lever w) needs s c = F w, i.e.
  s = P A / c (A = 76 x 15 mm, c = 7.5 mm, the bond centroid's lever from the top edge): s = 3.8 N; the lift at the
  lower edge then needs F = s c / w = 0.38 N (the planned 0.3 N estimate).
  Placement: `on_table` = the pad's (x, y) on the table and `rest_z` = the pad's height (12 mm): the sheet lies on the
  pad's top face, shifted `overhang` (default 3 mm) toward -y so its free lower edge stands 3 mm past the pad's front
  edge (stand-in for the free edge's curl that lets a fingertip get under it; text.md adaptation).
  Logged extra: `<name>_stuck_pad`, `<name>_stuck_door` (number of patch contacts within the gap with each).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
LIGHT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.999 0.9999 0.001" priority="2"'
BITS = 'contype="16" conaffinity="17"'
EDGE_INSET = 0.0005                       # chosen: the sheet collider 0.5 mm in from the pad's side edges (coincident
                                          # box edges gave degenerate box-box contacts at a yaw: R8-2 dbg3)
ADHESIVE_BIT = 1024                       # the substrate bit (grasp_object / a4_static params adhesive_substrate)
TOGGLE_FRAC, REARM_FRAC = 0.85, 0.30      # chosen: the cam flips past 85 % of the stroke, re-arms above 30 %
LATCH_N = 10.0                            # chosen: the latch holds the tip at its stop with 10 N (rigid cam stand-in)

PEN = {"length": 0.14, "diameter": 0.010, "mass": 0.010, "click_N": 4.0, "F0": 1.0, "stroke": 0.004,
       "tip_out": 0.0015, "tip_r": 0.0005, "plunger_r": 0.003, "plunger_proud": 0.008, "arm": 0.02, "damping": 1.0,
       "k_tip": 2000.0, "open": False,
       "rgba": (0.12, 0.25, 0.60, 1.0), "plunger_rgba": (0.85, 0.85, 0.88, 1.0), "tip_rgba": (0.2, 0.2, 0.2, 1.0)}
NOTE = {"size": [0.076, 0.076, 0.0001], "collider_t": 0.001, "mass": 0.00045, "adhesive_strip": 0.015,
        "peel_N_per_m": 25.0, "gap": 0.001, "rest_z": 0.012, "overhang": 0.003, "pad": "pad_block",
        "door": "door_board", "rgba": (0.98, 0.90, 0.35, 1.0), "contact": "light"}
NOTE_REFS = ["US 7,718,241 B2 (Multi-functional stack of repositionable sheets): Post-it Note adhesion typically 24-28 "
             "g/cm, 90 deg peel at 30.8 cm/min",
             "3M ScotchPad Repositionable Tape Pad 802 technical data sheet: 180 deg peel 0.18 N/cm (ASTM D3330), "
             "Post-it repositionable adhesive (cross-check)",
             "derivation as e6_yogurt's rigid strips: s = P A / c"]


def plunger_force(q: float, d: dict) -> float:
    """Return force (N, pushing the plunger back out) at depression q (m)."""
    s, F0, F1 = d["stroke"], d["F0"], d["click_N"]
    pts = [(0.0, F0), (0.75 * s, F1), (TOGGLE_FRAC * s, 0.6 * F1), (s, 0.9 * F1)]
    if q <= 0.0:
        return F0 + (F1 - F0) * q / (0.75 * s)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if q <= x1:
            return y0 + (y1 - y0) * (q - x0) / (x1 - x0)
    return pts[-1][1]


class ClickPenHook(Hook):
    """The plunger's force-travel curve and the push-push latch that holds the tip out or in (pen's own joints only)."""

    def __init__(self, name: str, d: dict):
        self.name, self.d = name, d
        self.open0 = bool(d.get("open", False))
        self.open, self.armed, self.clicks = self.open0, True, 0

    def bind(self, model, data) -> None:
        import mujoco
        j = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.jp, self.jt = j(f"{self.name}_plunger_slide"), j(f"{self.name}_tip_slide")
        self.qp, self.qt = int(model.jnt_qposadr[self.jp]), int(model.jnt_qposadr[self.jt])
        self.kp, self.kt = float(model.jnt_stiffness[self.jp]), float(model.jnt_stiffness[self.jt])

    def _springs(self, model, data) -> None:
        q = float(data.qpos[self.qp])
        model.qpos_spring[self.qp] = q - plunger_force(q, self.d) / self.kp       # passive -k (q - ref) = -F(q)
        hold = LATCH_N / self.kt
        model.qpos_spring[self.qt] = (self.d["tip_out"] + hold) if self.open else -hold

    def reset(self, model, data) -> None:
        self.open, self.armed, self.clicks = self.open0, True, 0
        self._springs(model, data)

    def before_step(self, model, data) -> None:
        self._springs(model, data)

    def after_step(self, model, data) -> None:
        q, s = float(data.qpos[self.qp]), self.d["stroke"]
        if self.armed and q >= TOGGLE_FRAC * s - 1e-6:
            self.open, self.armed, self.clicks = not self.open, False, self.clicks + 1
        elif not self.armed and q < REARM_FRAC * s:
            self.armed = True

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_tip": float(data.qpos[self.qt]), f"{self.name}_plunger": float(data.qpos[self.qp]),
                f"{self.name}_open": float(self.open), f"{self.name}_clicks": float(self.clicks)}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"open": bool(self.open), "armed": bool(self.armed), "clicks": int(self.clicks)}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self.open = bool(state.get("open", self.open0))
        self.armed = bool(state.get("armed", True))
        self.clicks = int(state.get("clicks", 0))
        self._springs(model, data)


def _pose(ctx, lift):
    p = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    return p + np.array([0.0, 0.0, lift]), q / np.linalg.norm(q)


@register("a19_click_pen")
def build_click_pen(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**PEN, **{k: v for k, v in (params or {}).items() if k in PEN}}
    L, R = d["length"], d["diameter"] / 2
    pos, quat = _pose(ctx, R)
    xb, xn1, xn2 = L / 2 - 0.015, L / 2 - 0.0062, L / 2 - 0.0012       # barrel end, cone steps, nose end
    rt, out = d["tip_r"], d["tip_out"]
    c = f'{PROP} {BITS}'
    m_t, m_p = 0.0005, 0.001
    m_b = d["mass"] - m_t - m_p
    Ib = (m_b * R * R / 2, m_b * (3 * R * R + L * L) / 12, m_b * (3 * R * R + L * L) / 12)
    kp = (d["click_N"] - d["F0"]) / (0.75 * d["stroke"])
    kt = d["k_tip"]
    hold = LATCH_N / kt
    tip0 = L / 2 - out - rt                       # tip sphere centre at q = 0 (outer point tip_out inside tip_local)
    pr, pp = d["plunger_r"], d["plunger_proud"]
    xml = (
        f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
        f'  <freejoint name="{name}_free"/>\n'
        f'  <inertial pos="0 0 0" mass="{f(m_b)}" diaginertia="{fv(Ib)}"/>\n'
        f'  <geom name="{name}_barrel" type="cylinder" fromto="{f(-L / 2)} 0 0 {f(xb)} 0 0" size="{f(R)}" mass="0" {c} '
        f'rgba="{fv(d["rgba"])}"/>\n'
        f'  <geom name="{name}_cone" type="cylinder" fromto="{f(xb)} 0 0 {f(xn1)} 0 0" size="{f(0.6 * R)}" mass="0" '
        f'{c} rgba="{fv(d["rgba"])}"/>\n'
        f'  <geom name="{name}_nose" type="cylinder" fromto="{f(xn1)} 0 0 {f(xn2)} 0 0" size="0.0008" mass="0" {c} '
        f'rgba="0.75 0.75 0.78 1"/>\n'
        f'  <geom name="{name}_clip" type="box" size="0.022 0.0015 0.001" pos="{f(-L / 2 + 0.03)} 0 {f(R + 0.001)}" '
        f'mass="0" {c} rgba="0.75 0.75 0.78 1"/>\n'
        f'  <body name="{name}_plunger" pos="{f(-L / 2)} 0 0">\n'
        f'    <joint name="{name}_plunger_slide" type="slide" axis="1 0 0" range="0 {f(d["stroke"])}" limited="true" '
        f'stiffness="{f(kp)}" springref="{f(-d["F0"] / kp)}" damping="{f(d["damping"])}" armature="{f(d["arm"])}" '
        f'solreflimit="0.004 1" solimplimit="0.95 0.99 0.0002"/>\n'
        f'    <inertial pos="{f(-pp / 2)} 0 0" mass="{f(m_p)}" diaginertia="1e-8 1e-8 1e-8"/>\n'
        f'    <geom name="{name}_button" type="cylinder" fromto="{f(-pp)} 0 0 0.002 0 0" size="{f(pr)}" mass="0" {c} '
        f'rgba="{fv(d["plunger_rgba"])}"/>\n'
        f'  </body>\n'
        f'  <body name="{name}_tip" pos="{f(tip0)} 0 0">\n'
        f'    <joint name="{name}_tip_slide" type="slide" axis="1 0 0" range="0 {f(out)}" limited="true" '
        f'stiffness="{f(kt)}" springref="{f((out + hold) if d["open"] else -hold)}" damping="{f(d["damping"])}" '
        f'armature="{f(d["arm"])}" solreflimit="0.004 1" solimplimit="0.95 0.99 0.0002"/>\n'
        f'    <inertial pos="0 0 0" mass="{f(m_t)}" diaginertia="1e-9 1e-9 1e-9"/>\n'
        f'    <geom name="{name}_ball" type="sphere" size="{f(rt)}" mass="0" {LIGHT} {BITS} '
        f'rgba="{fv(d["tip_rgba"])}"/>\n'
        f'  </body>\n</body>')
    const = {"entity": name, "kind": "click_pen", "length": L, "diameter": 2 * R, "mass": d["mass"],
             "tip_local": [L / 2, 0.0, 0.0], "tip_out": out, "stroke": d["stroke"], "click_N": d["click_N"],
             "F0": d["F0"], "toggle_frac": TOGGLE_FRAC, "rearm_frac": REARM_FRAC, "latch_N": LATCH_N,
             "button_local": [-L / 2 - pp, 0.0, 0.0], "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
             "joints": {"plunger": f"{name}_plunger_slide", "tip": f"{name}_tip_slide"},
             "parts": [f"{name}_plunger", f"{name}_tip"],
             "aabb": [[-L / 2 - pp, -R, -R], [L / 2, R, R + 0.002]],
             "numerics": "armature 0.02 kg on both slides, damping 1 N s/m (chosen; explicit-spring stability)"}
    return ObjectParts(name=name, worldbody=xml,
                       entities={name: [name, f"{name}_plunger", f"{name}_tip"]},
                       object_frames={name: name}, constants={name: const}, hooks=[ClickPenHook(name, d)])


class NoteLog(Hook):
    """Read-only: how many patch contacts are within the gap of the pad / the door (logged extra)."""

    def __init__(self, name: str, pad: str, door: str):
        self.name, self.pad, self.door = name, pad, door

    def bind(self, model, data) -> None:
        import mujoco
        g = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.gp = {g(f"{self.name}_strip{k}") for k in range(64)} - {-1}
        self.gpad, self.gdoor = g(self.pad), g(self.door)

    def extra(self, model, data) -> dict[str, Any]:
        npad = ndoor = 0
        for i in range(data.ncon):
            c = data.contact[i]
            pair = {int(c.geom1), int(c.geom2)}
            if pair & self.gp and c.dist <= 0.001 + 1e-9:
                npad += self.gpad in pair
                ndoor += self.gdoor in pair
        return {f"{self.name}_stuck_pad": float(npad), f"{self.name}_stuck_door": float(ndoor)}


@register("a19_sticky_note")
def build_sticky_note(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**NOTE, **{k: v for k, v in (params or {}).items() if k in NOTE}}
    w = float(d["size"][0])
    t = float(d["collider_t"])
    pos, quat = _pose(ctx, float(d["rest_z"]) + t / 2)
    w_, x_, y_, z_ = quat                                       # the overhang along the note's own -y (yawed starts)
    pos = pos + float(d["overhang"]) * np.array([-2 * (x_ * y_ - w_ * z_), -(1 - 2 * (x_ * x_ + z_ * z_)), -2 * (y_ * z_ + w_ * x_)])
    st = float(d["adhesive_strip"])
    A, cbar = w * st, st / 2
    s = d["peel_N_per_m"] * A / cbar                           # s = P A / c
    F_lift = s * cbar / w
    m = d["mass"]
    I = (m * w * w / 12, m * w * w / 12, m * w * w / 6)
    py = w / 2 - st / 2
    an = f"{name}_adhesive"
    gap = float(d["gap"])
    # the patch: N_X x 2 spheres of radius t / 2 (their bottoms on the sheet's back face) spread over the strip; sphere-box
    # contacts are one point each with the face normal (a thin box on a box gave edge normals at a yaw: R8-2 dbg3)
    rs, nx = t / 2, 5
    xs = np.linspace(-(w / 2 - 0.004), w / 2 - 0.004, nx)
    ys = (py - st / 4, py + st / 4)
    spots = [(x, y) for y in ys for x in xs]
    cc = LIGHT if d["contact"] == "light" else PROP
    xml = (
        f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
        f'  <freejoint name="{name}_free"/>\n'
        f'  <inertial pos="0 0 0" mass="{f(m)}" diaginertia="{fv(I)}"/>\n'
        f'  <geom name="{name}_sheet" type="box" size="{f(w / 2 - EDGE_INSET)} {f(w / 2)} {f(t / 2)}" mass="0" {cc} {BITS} '
        f'rgba="{fv(d["rgba"])}"/>\n'
        f'  <body name="{name}_patch">\n'
        f'    <inertial pos="0 {f(py)} 0" mass="1e-7" diaginertia="1e-12 1e-12 1e-12"/>\n'
        + "".join(f'    <geom name="{name}_strip{k}" type="sphere" size="{f(rs)}" pos="{f(x)} {f(y)} 0" mass="0" '
                  f'contype="0" conaffinity="{ADHESIVE_BIT}" margin="0" gap="{f(gap)}" {cc} rgba="0 0 0 0" '
                  f'group="3"/>\n' for k, (x, y) in enumerate(spots))
        + '  </body>\n</body>')
    act = (f'<general name="{an}" body="{name}_patch" gainprm="0" biastype="affine" biasprm="{f(s)} 0 0" '
           f'ctrlrange="0 1" ctrllimited="true"/>')
    spec = {"actuator": an, "strength": float(f(s)), "margin": 0.0, "gap": gap,
            "patch_geoms": [f"{name}_strip{k}" for k in range(len(spots))],
            "patch": {"pos": [0.0, round(py, 9), 0.0],
                      "size": [round(float(xs[-1]) + rs, 9), round(st / 4 + rs, 9), round(rs, 9)]},
            "peel_N_per_m": d["peel_N_per_m"], "bond_area_m2": round(A, 9), "lever_m": round(cbar, 6),
            "lift_force_free_edge_N": round(F_lift, 4), "refs": list(NOTE_REFS)}
    const = {"entity": name, "kind": "sticky_note", "size": [w, w, float(d["size"][2])], "collider_t": t, "mass": m,
             "adhesive_strip": st, "front_local": [0.0, 0.0, t / 2], "up_axis": [0, 0, 1],
             "adhesive_edge_axis": [0, 1, 0], "overhang": d["overhang"], "adhesion": [spec],
             "substrates": [d["pad"], d["door"]], "adhesive_bit": ADHESIVE_BIT,
             "numerics": "1 mm card collider, light-part contact (chosen)"}
    parts = ObjectParts(name=name, worldbody=xml, entities={name: [name, f"{name}_patch"]},
                        object_frames={name: name}, constants={name: const},
                        hooks=[NoteLog(name, d["pad"], d["door"])])
    parts.actuator = act
    parts.actuator_ctrl = {an: 0.0}
    return parts
