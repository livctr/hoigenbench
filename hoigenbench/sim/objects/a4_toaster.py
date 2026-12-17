"""A two-slot pop-up toaster with a latching lever (task make_toast / ADL-008): type `a4_toaster`.

    - {name: toaster, type: a4_toaster, on_table: [x, y], yaw_deg: 90, params: {}}

A static housing (fixed to the table like K's fixtures' mounts: a stand-in for a 1-2 kg appliance that is pressed
straight down) with two slots, and ONE moving body on a vertical slide joint: the bread carriage (a rack plate in each
slot, on which the slices stand) and the lever knob outside the housing's right-hand end (its +x end in the toaster
frame), moving together. Pressing the knob down lowers the carriage and the slices into the slots.

The mechanism is the object's own (the remote.py / fixtures.py pattern): a ToasterHook sets the slide joint's spring
reference before every physics step so that the passive joint force equals the lever's force law at the joint's own
position; it never writes qpos / qvel / qfrc / xfrc and reads nothing but the joint's position. Force law (q = the
carriage's downward travel, m; + = down):
    return spring        F = -(F0 + k q)                 F0 = 4 N preload, k = 80 N/m (11.2 N at the 90 mm bottom)
    catch detent         F -= Fd sin(pi (q - (qc - w)) / w) on [qc - w, qc]     Fd = 4 N, qc = 84 mm, w = 10 mm
    latch                once q >= qc the latch engages (state, logged) and holds: for q < qh, F += kc (qh - q)
                         (qh = 82 mm, kc = 3000 N/m: a stiff catch); it stays engaged for the rest of the episode
                         (a toast cycle, 2-3 min, is longer than the episode; the release is not modelled)
plus joint damping 6 N s/m, dry friction 0.5 N and stiff end stops (solreflimit 0.004). So a press below ~13 N (static, with two slices on
the rack) stops in the detent short of the catch and the lever comes back up when let go; a full press past the catch
latches it; the carriage's weight (~1 N, ~1.5 N with two slices) is below the 4 N preload, so it never moves or latches
by itself (rig).

Numbers (estimates unless stated): lever force to latch 8-15 N and
carriage travel 80-110 mm ("not found; estimate"); IEC TS 62835:2015 has force (6.4) and lever (7.5.4) clauses whose
values are not in the free preview (V, existence only); housing 280 x 170 x 190 mm and slots 135 x 36 mm (a common
two-slot "wide slot" toaster: estimate); carriage + knob 0.10 kg (estimate). Slot depth: the carriage's rack is 50 mm
below the top at rest (a 108 mm slice stands 58 mm out) and 140 mm below it when down (the slice 32 mm inside).

Frame: origin on the table under the housing's centre; x along the slots (the knob at +x), y across them, z up;
`yaw_deg` turns it. Logged: the carriage + knob as object `<name>` (its frame moves down with the lever: the rubric
re-checks the lever from this pose), the housing as entity `<name>_mount`; extra/<name>_lever_q (m) and
extra/<name>_latched (0 / 1). Constants: kind toaster, entity, parts [<name>_mount], joint {name, type slide, axis
(world, down), range, units m, q_catch, q_hold, travel}, slots [{box_local, box_world}], knob {centre_local, half},
model (the force law), mount_pos / mount_quat, refs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register

FURN = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1"'
PROP = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
        'contype="16" conaffinity="17"')
DEFAULTS = {
    "size": [0.28, 0.17, 0.19],          # housing x y z (m), estimate
    "slot": [0.135, 0.036],              # slot length x width (m), estimate (fits the 121 x 12.7 mm slice)
    "slot_y": 0.035,                     # slot centres at y = +-0.035
    "rack_down": 0.05,                   # rack 50 mm below the top at q = 0 (estimate)
    "travel": 0.09,                      # carriage travel (m): "80-110 mm" (estimate)
    "carriage_mass": 0.10,               # kg, estimate
    "F0": 4.0, "k": 80.0,                # return spring: 4 N preload, 80 N/m (estimate: ~13 N to latch with the catch)
    "Fd": 4.0, "q_catch": 0.084, "w": 0.010,      # catch detent (N, m, m), estimate
    "q_hold": 0.082, "k_catch": 3000.0,  # latch hold (m, N/m), chosen (stiff catch; omega ~170 rad/s << 1000 at 2 ms)
    "damping": 6.0, "frictionloss": 0.5, # N s/m, N: estimate (6 N s/m: a step press of 8 N overshot to the catch at 3)
    "rgba": [0.85, 0.85, 0.88, 1.0],
    "knob_out": None,                    # opt-in: knob protrusion past the end wall (m); None = 0.03 (old)
    "knob_top_down": None,               # opt-in: knob top below the housing top at q = 0 (m); None = rack_down - 0.02 (old)
    "knob_gap": None,                    # opt-in: knob-to-end-wall gap (m); None = flush (old)
}


def _f(*v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _yawq(yaw_deg: float) -> np.ndarray:
    a = np.radians(float(yaw_deg)) / 2
    return np.array([np.cos(a), 0, 0, np.sin(a)])


def _rot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v, float)


def lever_force(m: dict, q: float, latched: bool) -> float:
    """Generalised force on the carriage (N, + = down) of the spring, the detent and the latch at travel q."""
    F = -(m["F0"] + m["k"] * q)
    lo = m["q_catch"] - m["w"]
    if lo <= q <= m["q_catch"]:
        F -= m["Fd"] * math.sin(math.pi * (q - lo) / m["w"])
    if latched and q < m["q_hold"]:
        F += m["k_catch"] * (m["q_hold"] - q)
    return F


class ToasterHook(Hook):
    """The lever's force law through the slide joint's spring reference (from the joint's own position) and the latch
    state; logs <name>_lever_q and <name>_latched."""

    def __init__(self, name: str, joint: str, model: dict):
        self.name, self.joint, self.m = name, joint, dict(model)
        self.latched = False

    def bind(self, model, data) -> None:
        import mujoco
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint)
        self.qadr = int(model.jnt_qposadr[jid])
        self.k = float(model.jnt_stiffness[jid])

    def _apply(self, model, data) -> None:
        q = float(data.qpos[self.qadr])
        if q >= self.m["q_catch"]:
            self.latched = True
        model.qpos_spring[self.qadr] = q + lever_force(self.m, q, self.latched) / self.k   # passive -k(q - ref) = F

    def reset(self, model, data) -> None:
        self.latched = False
        self._apply(model, data)

    def before_step(self, model, data) -> None:
        self._apply(model, data)

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_lever_q": float(data.qpos[self.qadr]), f"{self.name}_latched": float(self.latched)}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"latched": bool(self.latched)}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self.latched = bool(state.get("latched", False))
        self._apply(model, data)


@register("a4_toaster")
def build_a4_toaster(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**DEFAULTS, **(params or {})}
    o = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.asarray(ctx.quat, float) if ctx.quat is not None else _yawq(p.get("yaw_deg", 0.0))
    X, Y, Z = (float(v) for v in p["size"])
    sl, sw = (float(v) for v in p["slot"])
    sy = float(p["slot_y"])
    hb = 0.005                                                   # bottom plate half thickness
    zc, hz = (Z + 2 * hb) / 2, (Z - 2 * hb) / 2                  # wall blocks from the plate's top to the top
    y_in = [-sy - sw / 2, -sy + sw / 2, sy - sw / 2, sy + sw / 2]  # slot edges in y
    blocks = [  # (centre, half) of the housing's solid blocks around the two slot cavities
        ((0, 0, hb), (X / 2, Y / 2, hb)),
        ((-(X / 2 + sl / 2) / 2, 0, zc), ((X / 2 - sl / 2) / 2, Y / 2, hz)),
        (((X / 2 + sl / 2) / 2, 0, zc), ((X / 2 - sl / 2) / 2, Y / 2, hz)),
        ((0, (-Y / 2 + y_in[0]) / 2, zc), (sl / 2, (y_in[0] + Y / 2) / 2, hz)),
        ((0, 0, zc), (sl / 2, y_in[2], hz)),
        ((0, (Y / 2 + y_in[3]) / 2, zc), (sl / 2, (Y / 2 - y_in[3]) / 2, hz)),
    ]
    rgba = _f(*p["rgba"])
    mount = "\n  ".join(f'<geom name="{name}_mount_{k}" type="box" pos="{_f(*c)}" size="{_f(*h)}" rgba="{rgba}" {FURN}/>'
                        for k, (c, h) in enumerate(blocks))
    z_rack = Z - float(p["rack_down"])
    knob_c = np.array([X / 2 + 0.015, 0.0, z_rack + 0.01])
    knob_h = np.array([0.015, 0.015, 0.01])
    if p.get("knob_out") is not None:      # opt-in (make_toast v4): knob protrusion past the end wall (m)
        ko = float(p["knob_out"])
        knob_c[0], knob_h[0] = X / 2 + ko / 2, ko / 2
    if p.get("knob_top_down") is not None:  # opt-in: knob top below the housing top at q = 0 (m)
        knob_c[2] = Z - float(p["knob_top_down"]) - knob_h[2]
    if p.get("knob_gap") is not None:       # opt-in (make_toast v5): gap between the knob and the end wall (m);
        knob_c[0] += float(p["knob_gap"])    # a flush knob rubbed the wall at yaw 0 and jammed the slide (run l0)
    cm = float(p["carriage_mass"])
    carr = (f'<geom name="{name}_rack0" type="box" pos="{_f(0, -sy, z_rack - 0.002)}" size="{_f(sl / 2 - 0.004, sw / 2 - 0.003, 0.002)}" '
            f'mass="{cm * 0.3:.6g}" rgba="0.4 0.4 0.42 1" {PROP}/>\n    '
            f'<geom name="{name}_rack1" type="box" pos="{_f(0, sy, z_rack - 0.002)}" size="{_f(sl / 2 - 0.004, sw / 2 - 0.003, 0.002)}" '
            f'mass="{cm * 0.3:.6g}" rgba="0.4 0.4 0.42 1" {PROP}/>\n    '
            f'<geom name="{name}_knob" type="box" pos="{_f(*knob_c)}" size="{_f(*knob_h)}" mass="{cm * 0.4:.6g}" '
            f'rgba="0.1 0.1 0.1 1" {PROP}/>')
    k = float(p["k"])
    jn = f"{name}_slide"
    joint = (f'<joint name="{jn}" type="slide" axis="0 0 -1" range="0 {float(p["travel"]):.6g}" limited="true" '
             f'stiffness="{k:.6g}" springref="{-float(p["F0"]) / k:.6g}" damping="{float(p["damping"]):.6g}" '
             f'frictionloss="{float(p["frictionloss"]):.6g}" solreflimit="0.004 1" solimplimit="0.95 0.99 0.001"/>')   # stiff stops
    xml = (f'<body name="{name}_mount" pos="{_f(*o)}" quat="{_f(*q)}">\n  {mount}\n'
           f'  <body name="{name}_lever" pos="0 0 0">\n    {joint}\n    {carr}\n  </body>\n</body>')
    slots = []
    for s in (-sy, sy):
        lo, hi = np.array([-sl / 2, s - sw / 2, 2 * hb]), np.array([sl / 2, s + sw / 2, Z + 0.07])
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        w = np.array([o + _rot(q, c) for c in corners])
        slots.append({"box_local": [lo.tolist(), hi.tolist()], "box_world": [w.min(0).tolist(), w.max(0).tolist()],
                      "top_z_local": Z})
    model = {key: float(p[key]) for key in ("F0", "k", "Fd", "q_catch", "w", "q_hold", "k_catch")}
    const = {"entity": name, "kind": "toaster", "parts": [f"{name}_mount"], "mass": cm,
             "mount_pos": o.tolist(), "mount_quat": q.tolist(), "size": [X, Y, Z],
             "joint": {"name": jn, "type": "slide", "axis_world": (-_rot(q, [0, 0, 1])).tolist(),
                       "range": [0.0, float(p["travel"])], "units": "m", "q_closed": 0.0,
                       "q_catch": float(p["q_catch"]), "q_hold": float(p["q_hold"]), "travel": float(p["travel"])},
             "slots": slots, "rack_z_local": z_rack,
             "knob": {"centre_local": knob_c.tolist(), "half": knob_h.tolist()}, "model": model,
             "refs": ["lever force 8-15 N, travel 80-110 mm: estimates",
                      "IEC TS 62835:2015 6.4 / 7.5.4 (force, lever clauses; values not seen)"]}
    out = ObjectParts(name=name, worldbody=xml, entities={name: [f"{name}_lever"], f"{name}_mount": [f"{name}_mount"]},
                      constants={name: const}, hooks=[ToasterHook(name, jn, model)])
    out.object_frames = {name: f"{name}_lever"}
    return out
