"""`remote`: a TV remote control (ADL-096, tasks/tv_remote) with a rubber-dome power button that has travel and force.

Case: a rounded slab, `length` x `width` x `height` = 170 x 47 x 22 mm (the LG AKB75675311 standard remote's listed
47 x 170 x 22 mm, lg.com/sg product page, verified 2026-11-14), all four long edges rounded with `edge_radius` 7 mm
(one smooth convex hull, visible: no hidden collider), on four 1.5 mm rubber feet that stand 0.5 mm proud of the
bottom (four stable support contacts instead of one rocking mesh-plane contact; real remotes have such feet).
Mass 0.090 kg (derived: LG's listed net 67 g + two AAA cells at 11.5 g each, Energizer EN92 datasheet; whether LG's
67 g excludes the batteries is unverified), centre of mass at the geometric centre (descriptive).

Frame = the centre of the hull's bottom face (the feet reach 0.5 mm below it), +x = the front (the IR end), +z = the
top-face normal. `on_table` puts the feet on the table top.

Power button: a 10 mm disc (`button_radius` 5 mm) on the top face, centred across the width, `button_x` 25 mm behind
the front end, its top 1.5 mm proud of the case. It is a child body on a slide joint along -z (`<name>_button_slide`,
q = depression in m, 0 = up) with range [0, `travel`]: the up stop holds it against a preload, the down stop is the
bottom-out. Force-travel (the force the button pushes back with, as a function of depression; a silicone rubber dome
with a carbon contact pill):

    q:   0 ........ S1 = 0.55 travel ........ S2 = 0.86 travel ........ travel = 1.1 mm (bottom-out stop)
    F:   F0 0.30 N -> F1 1.80 N (peak)  ->  F2 0.90 N (contact) -> F3 2.50 N
         rise                            snap (the click)          pill compression

  * F1 = 1.8 N, travel 1.1 mm, snap ratio (F1 - F2) / F1 = 50 %: N&H Technology "Design Guide - Silicone Rubber
    Keypads" (typical actuation force 180 +- 50 cN, stroke 1.1 +- 0.1 mm, snap ratio 50 +- 10 %; verified). Diamond
    HMI "Rubber Keypad Design Guide 2025" recommends 125-150 g with a 40-60 % snap ratio (verified): F1 sits at the
    top of that band, inside N&H's.
  * F0 = 0.30 N (the return force that keeps the key up; Diamond HMI: 30-35 g, verified), F3 = 2.5 N (over-stroke
    force at the bottom: chosen, no number found), S1 = 0.55 travel (chosen: keyboard rubber domes break away at
    2.0-2.5 mm of 3.3-4.3 mm, Armstrong et al. 1994 AIHA J 55:30-35, verified abstract), S2 = 0.86 travel
    (electrical contact near the bottom, as carbon-pill domes close after the snap; chosen).
  * Electrical contact ("the remote sends") when q >= S2; it opens again only when q < RELEASE_FRAC x travel (the
    dome re-forms: hysteresis, chosen), and a closure counts as a new press only after the contact stayed open for
    DEBOUNCE_S = 30 ms (chosen: remote keypad scanners debounce for tens of ms; an impact rebound of the button is not
    a second press, a human double tap, >= ~0.1 s apart, is). One press = one command, however long it is held (no
    auto-repeat counted). PressDetector implements this; the TV (tv.py) uses the same detector.

The dome is a nonlinear spring between the button and the case. MuJoCo's joint spring is linear, so the object's
hook (RemoteHook) sets the joint's spring reference before every physics step so that the passive spring force at
the current depression equals F(q) above: an internal force of the object (button <-> case), from the button's own
position only; it moves nothing else and never writes qpos / qvel / qfrc. Without the hook (e.g. a planning copy of
the XML) the joint is a linear spring F0 + k1 q (the curve's first segment). Damping 2 N s/m and armature 0.02 kg
on the slide (chosen: the 0.5 g key alone would be explicit-spring unstable at dt 2 ms; the armature adds 20 g of
effective mass along the 1.1 mm travel only).

Bitmasks: contype 16 / conaffinity 17, as the probe's shoe: meets the body, the table and furniture (contype 1) and
other contype-16 props. The button is a child of the case, so they never collide with each other (MuJoCo's parent
filter); the button meets the body and the table like the case.

Logged: entities `<name>` (case) and `<name>_button`; object frame `<name>`; obs / log extra
`<name>_button_depth` (m), `<name>_button_closed` (0/1: the contact is closed; a person feels the click),
`<name>_presses` (closures so far). Constants: kind "remote", dims, mass, up_axis, front_axis, button {centre (top
centre at rest, object frame), radius, proud, travel, S1, S2, release, F0, F1, F2, F3, k1}, ir {origin (front-face
centre, object frame), axis}, parts [<name>_button], aabb.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

# fractions of the travel: fixed (not task parameters) so that other mechanisms (tv.py) read the same contact point
PEAK_FRAC = 0.55            # S1: the dome's peak force
CONTACT_FRAC = 0.86         # S2: the carbon pill closes the contact
RELEASE_FRAC = 0.40         # the contact opens again once the button is back above this depression (dome hysteresis)
DEBOUNCE_S = 0.030          # ... and a new press counts only after the contact stayed open this long (key-scan debounce)

DEFAULTS: dict[str, Any] = {
    "length": 0.170, "width": 0.047, "height": 0.022, "edge_radius": 0.007, "edge_segments": 6,
    "mass": 0.090,
    "foot_radius": 0.0015, "foot_proud": 0.0005, "foot_inset": 0.012,
    "button_x": 0.025,          # from the front end to the button centre
    "button_radius": 0.005, "button_proud": 0.0015, "travel": 0.0011,
    "F0": 0.30, "F1": 1.80, "F2": 0.90, "F3": 2.50,       # N
    "button_mass": 0.0005, "button_armature": 0.02, "button_damping": 2.0,
    "rgba": (0.13, 0.13, 0.14, 1.0), "button_rgba": (0.80, 0.12, 0.10, 1.0), "foot_rgba": (0.05, 0.05, 0.05, 1.0),
}
PROP_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
REMOTE_BITS = 'contype="16" conaffinity="17"'


def remote_dims(params: dict | None) -> dict:
    p = {**DEFAULTS, **(params or {})}
    d = {k: (float(v) if not isinstance(v, (tuple, list)) else tuple(v)) for k, v in p.items()}
    d["edge_segments"] = int(p["edge_segments"])
    T = d["travel"]
    d["S1"], d["S2"], d["S_rel"] = PEAK_FRAC * T, CONTACT_FRAC * T, RELEASE_FRAC * T
    d["k1"] = (d["F1"] - d["F0"]) / d["S1"]
    return d


def dome_force(q, d: dict):
    """Force (N, > 0 = pushing the button up) of the rubber dome at depression q (m): piecewise linear."""
    xs = [0.0, d["S1"], d["S2"], d["travel"]]
    fs = [d["F0"], d["F1"], d["F2"], d["F3"]]
    q = np.asarray(q, float)
    out = np.interp(q, xs, fs)
    # beyond the stops (soft limits let the joint go slightly past them): continue the end segments' slopes
    lo = q < 0.0
    hi = q > d["travel"]
    if np.any(lo):
        out = np.where(lo, d["F0"] + d["k1"] * q, out)
    if np.any(hi):
        k3 = (d["F3"] - d["F2"]) / (d["travel"] - d["S2"])
        out = np.where(hi, d["F3"] + k3 * (q - d["travel"]), out)
    return out if out.ndim else float(out)


def hull_vertices(d: dict) -> np.ndarray:
    """The case: a rounded-rectangle cross-section (y, z) extruded along x; frame at the bottom-face centre."""
    L, W, H, r, n = d["length"], d["width"], d["height"], d["edge_radius"], d["edge_segments"]
    pts = []
    for cy, cz, a0 in ((W / 2 - r, H - r, 0.0), (-W / 2 + r, H - r, 90.0), (-W / 2 + r, r, 180.0),
                       (W / 2 - r, r, 270.0)):
        for k in range(n + 1):
            a = math.radians(a0 + 90.0 * k / n)
            pts.append((cy + r * math.cos(a), cz + r * math.sin(a)))
    v = [(x, y, z) for x in (-L / 2, L / 2) for (y, z) in pts]
    return np.asarray(v, float)


def button_centre(d: dict) -> np.ndarray:
    """Top centre of the button at rest, object frame."""
    return np.array([d["length"] / 2 - d["button_x"], 0.0, d["height"] + d["button_proud"]])


def ir_origin(d: dict) -> np.ndarray:
    """The IR emitter: the centre of the front face, object frame."""
    return np.array([d["length"] / 2, 0.0, d["height"] / 2])


class PressDetector:
    """Contact closure with hysteresis and debounce, from the button's depression (shared by RemoteHook and tv.py)."""

    def __init__(self, S2: float, S_rel: float, debounce_s: float = DEBOUNCE_S):
        self.S2, self.S_rel, self.debounce = float(S2), float(S_rel), float(debounce_s)
        self.closed, self.armed, self.t_open = False, True, None

    def reset(self, q: float, t: float) -> None:
        self.closed = q >= self.S2
        self.armed = not self.closed
        self.t_open = None if self.closed else t - self.debounce

    def update(self, q: float, t: float) -> bool:
        """Advance one step; True when this step's closure is a new press."""
        new = False
        if not self.closed and q >= self.S2:
            self.closed = True
            new = self.armed
            self.armed = False
        elif self.closed and q < self.S_rel:
            self.closed = False
            self.t_open = t
        if not self.closed and not self.armed and self.t_open is not None and t - self.t_open >= self.debounce:
            self.armed = True
        return new

    def get_state(self) -> dict:
        return {"closed": bool(self.closed), "armed": bool(self.armed),
                "t_open": None if self.t_open is None else float(self.t_open)}

    def set_state(self, st: dict) -> None:
        self.closed = bool(st.get("closed", False))
        self.armed = bool(st.get("armed", not self.closed))
        self.t_open = st.get("t_open")


class RemoteHook(Hook):
    """The rubber dome's nonlinear spring (the button's own force-travel curve) and the contact-closure counter."""

    def __init__(self, name: str, d: dict):
        self.name, self.d = name, d
        self.det = PressDetector(d["S2"], d["S_rel"])
        self.presses = 0

    @property
    def closed(self) -> bool:
        return self.det.closed

    def bind(self, model, data) -> None:
        import mujoco
        self.jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_button_slide")
        self.qadr = int(model.jnt_qposadr[self.jid])
        self.k1 = float(model.jnt_stiffness[self.jid])

    def _spring(self, model, data) -> None:
        q = float(data.qpos[self.qadr])
        # passive force -k1 (q - ref) = -F(q)  <=>  ref = q - F(q) / k1
        model.qpos_spring[self.qadr] = q - dome_force(q, self.d) / self.k1

    def reset(self, model, data) -> None:
        self.det.reset(float(data.qpos[self.qadr]), float(data.time))
        self.presses = 0
        self._spring(model, data)

    def before_step(self, model, data) -> None:
        self._spring(model, data)

    def after_step(self, model, data) -> None:
        if self.det.update(float(data.qpos[self.qadr]), float(data.time)):
            self.presses += 1

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_button_depth": float(data.qpos[self.qadr]),
                f"{self.name}_button_closed": float(self.closed),
                f"{self.name}_presses": float(self.presses)}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"det": self.det.get_state(), "presses": int(self.presses)}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self.det.set_state(state.get("det", {}))
        self.presses = int(state.get("presses", 0))
        self._spring(model, data)


@register("remote")
def build_remote(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = remote_dims(params)
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    pos = pos + np.array([0.0, 0.0, d["foot_proud"]])          # the feet stand on the given point
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    L, W, H = d["length"], d["width"], d["height"]
    common = f'{PROP_CONTACT} {REMOTE_BITS} group="0"'
    assets = f'<mesh name="{name}_hull_mesh" vertex="{fv(hull_vertices(d).ravel())}"/>'
    geoms = [f'<geom name="{name}_hull" type="mesh" mesh="{name}_hull_mesh" mass="0" {common} '
             f'rgba="{fv(d["rgba"])}"/>']
    fr, fp, fi = d["foot_radius"], d["foot_proud"], d["foot_inset"]
    for k, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, -1), (-1, 1)]):
        geoms.append(f'<geom name="{name}_foot{k}" type="sphere" size="{f(fr)}" '
                     f'pos="{fv((sx * (L / 2 - fi), sy * (W / 2 - d["edge_radius"] - 0.002), fr - fp))}" mass="0" '
                     f'{common} rgba="{fv(d["foot_rgba"])}"/>')
    m = d["mass"]
    I = (m * (W ** 2 + H ** 2) / 12, m * (L ** 2 + H ** 2) / 12, m * (L ** 2 + W ** 2) / 12)  # solid box (descriptive)
    bc = button_centre(d)
    rb = d["button_radius"]
    hb = 0.0015                                                # cap half-height: 3 mm tall, the lower half in the case
    ir = ir_origin(d)
    k1 = d["k1"]
    button = (f'<body name="{name}_button" pos="{fv(bc)}">\n'
              f'    <joint name="{name}_button_slide" type="slide" axis="0 0 -1" range="0 {f(d["travel"])}" '
              f'limited="true" stiffness="{f(k1)}" springref="{f(-d["F0"] / k1)}" damping="{f(d["button_damping"])}" '
              f'armature="{f(d["button_armature"])}" solreflimit="0.004 1" solimplimit="0.95 0.99 0.0002"/>\n'
              f'    <inertial pos="0 0 {f(-hb)}" mass="{f(d["button_mass"])}" diaginertia="1e-8 1e-8 1e-8"/>\n'
              f'    <geom name="{name}_button_cap" type="cylinder" size="{f(rb)} {f(hb)}" pos="0 0 {f(-hb)}" mass="0" '
              f'{common} rgba="{fv(d["button_rgba"])}"/>\n'
              f'  </body>')
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(H / 2)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  '
           + "\n  ".join(geoms) + "\n"
           f'  <site name="{name}_ir_emitter" pos="{fv(ir)}" size="0.002" rgba="0.9 0.2 0.2 0.0" group="5"/>\n'
           f'  {button}\n</body>')
    const = {
        "entity": name, "kind": "remote", "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
        "length": L, "width": W, "height": H, "edge_radius": d["edge_radius"], "mass": m,
        "foot_proud": d["foot_proud"],
        "aabb": [[-L / 2, -W / 2, -d["foot_proud"]], [L / 2, W / 2, H + d["button_proud"]]],
        "button": {"entity": f"{name}_button", "centre": bc.tolist(), "radius": rb, "proud": d["button_proud"],
                   "travel": d["travel"], "S1": d["S1"], "S2": d["S2"], "release": d["S_rel"],
                   "F0": d["F0"], "F1": d["F1"], "F2": d["F2"], "F3": d["F3"], "k1": k1,
                   "joint": f"{name}_button_slide"},
        "ir": {"origin": ir.tolist(), "axis": [1.0, 0.0, 0.0], "site": f"{name}_ir_emitter"},
        "parts": [f"{name}_button"],
    }
    return ObjectParts(name=name, assets=assets, worldbody=xml,
                       entities={name: [name], f"{name}_button": [f"{name}_button"]},
                       object_frames={name: name}, constants={name: const}, hooks=[RemoteHook(name, d)])
