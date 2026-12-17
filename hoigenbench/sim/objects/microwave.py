"""`microwave`: a countertop microwave oven with a push-button door release, a latching side-hinged door, a turntable
and a keypad (tasks/microwave_leftovers, ADL-052). New file; scene.py discovers it.

    - name: microwave
      type: microwave
      on_table: [-0.25, 0.05]       # the middle of the FRONT face (the door's back plane), on the table top
      params: {}

Frame (as K's fixtures): origin on the table top under the middle of the front face, x to the subject's right, y into
the oven, z up. The door hangs on the LEFT edge and opens toward the subject; the control panel is on the right.

Parts (every collider visible; nothing acts on the body). The housing is static, i.e. welded to the world, so MuJoCo's
parent filter does NOT remove contacts between it and its moving children: the closed door stands 1 mm in front of the
housing and the panel, and each key cap floats in front of the panel by its travel + 0.5 mm (no exclude pairs).
  * HOUSING (static, furniture contact bits): feet, cavity floor, top, left wall, back, the partition between the
    cavity and the control panel, and the control-panel block (front face flush with the closed door's front).
  * TURNTABLE (static child of the housing, entity `<name>_turntable`): a glass disc on the cavity floor. Real
    turntables rotate while the oven runs; the rotation is not modelled (the bowl is placed on a still plate).
  * DOOR (hinge on the left edge, vertical axis -z so that +q swings the free edge toward the subject; range
    [0, max_open]): a slab with a visual window. LATCH: while latched the hook narrows the hinge's upper limit to
    `latch_play_deg` (a stiff limit, like a latch hook: pulling the door does not open it); pressing the door-release
    button past its contact point unlatches it (upper limit back to max_open) and a pop-open spring (`pop_Nm` while
    q < `pop_end_deg`) pushes the door ajar, as push-button doors do; the latch re-engages when the door is pushed back
    within `latch_play_deg` with the button released. Internal to the object (the door vs its housing; the hook
    changes the hinge's own limit and spring reference only: the FixtureHook / RemoteHook pattern).
  * BUTTONS on the panel (each a slide joint along +y into the panel with a rubber-dome force-travel curve through
    remote.dome_force and remote.PressDetector, the remote.py mechanism): `door` (the door release, low on the panel),
    `min` (the "1 min" quick-start key) and `stop` (stop / clear).
  * LOGIC (MicrowaveHook): a new press of `min` with the door latched starts the oven (or adds 60 s); `stop` stops and
    clears; unlatching the door pauses it; the timer runs down while running.

Entities: `<name>` = the door (also the logged object frame), `<name>_housing`, `<name>_turntable`, `<name>_btn_door`,
`<name>_btn_min`, `<name>_btn_stop`. Obs / log extra: `<name>_door_q` (rad), `<name>_latched`, `<name>_running`
(0/1), `<name>_remaining_s`, and per button `<name>_btn_<b>_depth` (m), `_closed`, `_presses`.

Numbers ([V] read on the source, [V-cit] in a listing / search summary, [D] derived, [E] estimate, [C] chosen):
  outer 0.472 x 0.335 x 0.272 m (18 19/32 x 13 13/64 x 10 45/64 in), cavity 0.333 x 0.320 x 0.231 m, turntable
    10.6 in (0.269 m): Sharp SMC0962KS 0.9 cu ft listing (ajmadison.com) [V-cit]; class: 0.9 cu ft countertop ovens
    are 18-19 in wide, 11-11.5 in high, ~14 in deep, turntables 10.5-12 in (LG LMC0975SB, GE GCST09N1W, Summit
    SCM853 listings) [V-cit]. The cavity depth used is 0.300 m so the walls fit inside the listed outer depth [E].
  wall / slab collider thickness 0.010 m, feet 0.010 m, door thickness 0.030 m [E]; door mass 1.0 kg [E]
  door range 100 deg [E]; hinge frictionloss 0.15 N m, damping 0.05 N m s/rad [E]
  pop-open 0.4 N m while q < 12 deg [C: the door springs ajar a few cm, as push-button doors do]; latch play 1 deg [C]
  door-release button 60 x 20 mm, travel 4 mm, force curve F0 1.0 / F1 5.0 / F2 3.0 / F3 8.0 N [E; a mechanical
    release; under the ADA 309.4 ceiling of 22.2 N, V]
  keys 30 x 15 mm, travel 0.8 mm, F0 0.5 / F1 3.0 / F2 1.5 / F3 4.0 N [E; membrane / tactile keys of 1.5-4.5 N]
  key layout (heights on the panel) [C]
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv, quat_to_mat
from .remote import PressDetector, dome_force

HOUSING_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
PROP_CONTACT = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
                'contype="16" conaffinity="17" group="0"')
VISUAL = 'contype="0" conaffinity="0" group="1"'
STOP_SOLREF = "0.005 1"
STOP_SOLIMP = "0.95 0.99 0.001"
BODY_RGBA = "0.88 0.88 0.86 1"
PANEL_RGBA = "0.20 0.20 0.22 1"
GLASS_RGBA = "0.15 0.18 0.20 0.6"
TT_RGBA = "0.80 0.90 0.92 0.7"
KEY_RGBA = {"door": "0.75 0.75 0.78 1", "min": "0.30 0.65 0.35 1", "stop": "0.80 0.20 0.15 1"}
PEAK_FRAC, CONTACT_FRAC, RELEASE_FRAC = 0.55, 0.86, 0.40      # as remote.py
KEY_GAP = 0.0005               # m between a bottomed-out key cap and the panel face [C]
DOOR_GAP = 0.001               # m between the closed door and the housing front [C]
DOOR_SIDE_GAP = 0.002          # m between the door's free edge and the panel: the edge's back corner swings 1.3 mm
                               # toward the panel at ~5 deg (dt sin q - dw (1 - cos q), derived) [D]

DEFAULTS: dict[str, Any] = {
    "width": 0.472, "depth": 0.335, "height": 0.272,
    "cavity_w": 0.333, "cavity_d": 0.300, "cavity_h": 0.231,
    "wall": 0.010, "feet": 0.010, "door_t": 0.030, "door_mass": 1.0,
    "turntable_r": 0.1346, "turntable_t": 0.006, "turntable_lift": 0.012,
    "max_open_deg": 100.0, "frictionloss": 0.15, "damping": 0.05,
    "pop_Nm": 0.4, "pop_end_deg": 12.0, "latch_play_deg": 1.0,
    "buttons": {
        "door": {"z": 0.055, "w": 0.060, "h": 0.020, "travel": 0.004, "F0": 1.0, "F1": 5.0, "F2": 3.0, "F3": 8.0},
        "min": {"z": 0.140, "w": 0.030, "h": 0.015, "travel": 0.0008, "F0": 0.5, "F1": 3.0, "F2": 1.5, "F3": 4.0},
        "stop": {"z": 0.185, "w": 0.030, "h": 0.015, "travel": 0.0008, "F0": 0.5, "F1": 3.0, "F2": 1.5, "F3": 4.0},
    },
    "button_mass": 0.002, "button_armature": 0.02, "button_damping": 2.0, "button_proud": 0.002,
    "run_add_s": 60.0,
}


def _key_dims(b: dict) -> dict:
    T = float(b["travel"])
    d = {k: float(b[k]) for k in ("F0", "F1", "F2", "F3")}
    d.update(travel=T, S1=PEAK_FRAC * T, S2=CONTACT_FRAC * T, S_rel=RELEASE_FRAC * T)
    d["k1"] = (d["F1"] - d["F0"]) / d["S1"]
    return d


def _box(name, c, h, attrs, rgba, mass=None) -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{rgba}" {attrs}{m}/>'


class MicrowaveHook(Hook):
    """Door latch + pop-open spring, the three keys' dome springs and press detection, the oven's run logic."""

    def __init__(self, name: str, d: dict, keys: dict[str, dict]):
        self.name, self.d, self.keys = name, d, keys
        self.det = {k: PressDetector(v["S2"], v["S_rel"]) for k, v in keys.items()}
        self.presses = {k: 0 for k in keys}
        self.latched, self.running, self.remaining = True, False, 0.0
        self.q_play = math.radians(float(d["latch_play_deg"]))
        self.q_max = math.radians(float(d["max_open_deg"]))
        self.q_pop = math.radians(float(d["pop_end_deg"]))

    def bind(self, model, data) -> None:
        import mujoco
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.dj = jid(f"{self.name}_door_hinge")
        self.dq = int(model.jnt_qposadr[self.dj])
        self.dk = float(model.jnt_stiffness[self.dj])
        self.kq = {k: int(model.jnt_qposadr[jid(f"{self.name}_btn_{k}_slide")]) for k in self.keys}
        self.kk = {k: float(model.jnt_stiffness[jid(f"{self.name}_btn_{k}_slide")]) for k in self.keys}

    def _apply(self, model, data) -> None:
        for k, kd in self.keys.items():
            q = float(data.qpos[self.kq[k]])
            model.qpos_spring[self.kq[k]] = q - dome_force(q, kd) / self.kk[k]
        q = float(data.qpos[self.dq])
        tau = float(self.d["pop_Nm"]) if (not self.latched and q < self.q_pop) else 0.0
        # passive -k (q - ref) = tau  <=>  ref = q + tau / k   (the nominal spring re-referenced: tau exactly)
        model.qpos_spring[self.dq] = q + tau / self.dk
        model.jnt_range[self.dj, 1] = self.q_play if self.latched else self.q_max

    def reset(self, model, data) -> None:
        for k in self.keys:
            self.det[k].reset(float(data.qpos[self.kq[k]]), float(data.time))
            self.presses[k] = 0
        self.latched, self.running, self.remaining = True, False, 0.0
        self._apply(model, data)

    def before_step(self, model, data) -> None:
        self._apply(model, data)

    def after_step(self, model, data) -> None:
        t = float(data.time)
        new = {k: self.det[k].update(float(data.qpos[self.kq[k]]), t) for k in self.keys}
        for k, v in new.items():
            self.presses[k] += int(v)
        q = float(data.qpos[self.dq])
        if self.latched and self.det["door"].closed:
            self.latched = False
            self.running = False                      # opening the door pauses the oven
        elif not self.latched and not self.det["door"].closed and q <= self.q_play:
            self.latched = True
        if new.get("stop"):
            self.running, self.remaining = False, 0.0
        if new.get("min") and self.latched:
            self.remaining = min(self.remaining + float(self.d["run_add_s"]), 99 * 60.0)
            self.running = True
        if self.running:
            self.remaining = max(0.0, self.remaining - float(model.opt.timestep))
            if self.remaining <= 0.0:
                self.running = False

    def extra(self, model, data) -> dict[str, Any]:
        out = {f"{self.name}_door_q": float(data.qpos[self.dq]), f"{self.name}_latched": float(self.latched),
               f"{self.name}_running": float(self.running), f"{self.name}_remaining_s": float(self.remaining)}
        for k in self.keys:
            out[f"{self.name}_btn_{k}_depth"] = float(data.qpos[self.kq[k]])
            out[f"{self.name}_btn_{k}_closed"] = float(self.det[k].closed)
            out[f"{self.name}_btn_{k}_presses"] = float(self.presses[k])
        return out

    def get_state(self, model, data) -> dict[str, Any]:
        return {"det": {k: v.get_state() for k, v in self.det.items()}, "presses": dict(self.presses),
                "latched": bool(self.latched), "running": bool(self.running), "remaining": float(self.remaining)}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        for k, v in state.get("det", {}).items():
            self.det[k].set_state(v)
        self.presses = {k: int(v) for k, v in state.get("presses", {}).items()} or self.presses
        self.latched = bool(state.get("latched", True))
        self.running = bool(state.get("running", False))
        self.remaining = float(state.get("remaining", 0.0))
        self._apply(model, data)


@register("microwave")
def build_microwave(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DEFAULTS, **(params or {})}
    d["buttons"] = {**DEFAULTS["buttons"], **(params or {}).get("buttons", {})}
    W, D, H = float(d["width"]), float(d["depth"]), float(d["height"])
    cw, cd, ch = float(d["cavity_w"]), float(d["cavity_d"]), float(d["cavity_h"])
    t, ft, dt = float(d["wall"]), float(d["feet"]), float(d["door_t"])
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    R0 = quat_to_mat(q0)
    x0 = -W / 2 + t                    # cavity left
    x1 = x0 + cw                       # cavity right = partition's left face
    zf = H - t - ch                    # cavity floor top
    pc_x0 = x1 + t                     # control panel block
    HC, R = HOUSING_CONTACT, BODY_RGBA
    g = []
    for i, sx in enumerate((-1, 1)):
        for j, sy in enumerate((0.1, 0.9)):
            g.append(_box(f"{name}_foot{i}{j}", (sx * (W / 2 - 0.03), sy * D, ft / 2), (0.02, 0.02, ft / 2), HC, PANEL_RGBA))
    g += [
        _box(f"{name}_floor", ((x0 + x1) / 2, cd / 2, (ft + zf) / 2), (cw / 2, cd / 2, (zf - ft) / 2), HC, R),
        _box(f"{name}_top", ((x0 + x1) / 2, cd / 2, H - t / 2), (cw / 2 + t, cd / 2, t / 2), HC, R),
        _box(f"{name}_left", (-W / 2 + t / 2, cd / 2, (ft + H) / 2), (t / 2, cd / 2, (H - ft) / 2), HC, R),
        _box(f"{name}_partition", (x1 + t / 2, cd / 2, (ft + H) / 2), (t / 2, cd / 2, (H - ft) / 2), HC, R),
        _box(f"{name}_back", (0.0, cd + (D - cd) / 2, (ft + H) / 2), (W / 2, (D - cd) / 2, (H - ft) / 2), HC, R),
        _box(f"{name}_panel", ((pc_x0 + W / 2) / 2, (cd - dt) / 2, (ft + H) / 2),
             ((W / 2 - pc_x0) / 2, (cd + dt) / 2, (H - ft) / 2), HC, PANEL_RGBA),
    ]
    housing_xml = "\n  ".join(g)
    # turntable (static child body)
    tr, tt, tl = float(d["turntable_r"]), float(d["turntable_t"]), float(d["turntable_lift"])
    tc = np.array([(x0 + x1) / 2, cd / 2, zf + tl + tt / 2])
    tt_xml = (f'<body name="{name}_turntable" pos="{fv(tc)}">'
              f'<geom name="{name}_turntable_disc" type="cylinder" size="{f(tr)} {f(tt / 2)}" rgba="{TT_RGBA}" {HC}/>'
              f'<geom name="{name}_turntable_ring" type="cylinder" pos="0 0 {f(-(tl + tt) / 2)}" size="{f(0.6 * tr)} '
              f'{f(tl / 2)}" rgba="{PANEL_RGBA}" {VISUAL}/></body>')
    # door: hinge at the front-left corner, slab over the cavity + left wall + partition
    dw = x1 + t + W / 2 - DOOR_SIDE_GAP
    dh = H - ft
    pivot = np.array([-W / 2, -dt - DOOR_GAP, ft])
    axis = np.array([0.0, 0.0, -1.0])
    k_nom = 1.0                                                        # N m / rad, re-referenced by the hook
    jx = (f'<joint name="{name}_door_hinge" type="hinge" axis="{fv(axis)}" range="0 {f(math.radians(d["max_open_deg"]))}" '
          f'limited="true" frictionloss="{f(d["frictionloss"])}" damping="{f(d["damping"])}" stiffness="{f(k_nom)}" '
          f'springref="0" solreflimit="{STOP_SOLREF}" solimplimit="{STOP_SOLIMP}"/>')
    door_xml = (f'<body name="{name}" pos="{fv(pivot)}">{jx}'
                + _box(f"{name}_door_slab", (dw / 2, dt / 2, dh / 2), (dw / 2, dt / 2, dh / 2), PROP_CONTACT, R,
                       mass=float(d["door_mass"]))
                + _box(f"{name}_door_window", (dw * 0.45, -0.0005, dh * 0.52), (dw * 0.33, 0.0005, dh * 0.32), VISUAL,
                       GLASS_RGBA) + "</body>")
    # buttons on the panel front (y = -dt), pressed along +y
    xp = (pc_x0 + W / 2) / 2
    keys, key_xml, key_const = {}, [], {}
    for k, b in d["buttons"].items():
        kd = _key_dims(b)
        keys[k] = kd
        bw, bh, pr = float(b["w"]), float(b["h"]), float(d["button_proud"])
        # the cap floats in front of the panel by its travel + 0.5 mm, so that even bottomed out it never touches the
        # panel (a contact with its own static housing is not filtered by MuJoCo: the housing is welded to the world)
        c = np.array([xp, -dt - KEY_GAP - kd["travel"] - pr, float(b["z"])])     # cap front face centre at rest
        jn = f"{name}_btn_{k}_slide"
        key_xml.append(
            f'<body name="{name}_btn_{k}" pos="{fv(c)}"><joint name="{jn}" type="slide" axis="0 1 0" '
            f'range="0 {f(kd["travel"])}" limited="true" stiffness="{f(kd["k1"])}" springref="{f(-kd["F0"] / kd["k1"])}" '
            f'damping="{f(d["button_damping"])}" armature="{f(d["button_armature"])}" solreflimit="{STOP_SOLREF}" '
            f'solimplimit="{STOP_SOLIMP}"/>'
            + _box(f"{name}_btn_{k}_cap", (0.0, pr / 2, 0.0), (bw / 2, pr / 2, bh / 2), PROP_CONTACT, KEY_RGBA[k],
                   mass=float(d["button_mass"])) + "</body>")
        key_const[k] = {"entity": f"{name}_btn_{k}", "joint": jn, "centre_world": [float(x) for x in p0 + R0 @ c],
                        "push_dir_world": [float(x) for x in R0 @ np.array([0.0, 1.0, 0.0])], "size": [bw, bh],
                        **{kk: float(v) for kk, v in kd.items()}}
    xml = (f'<body name="{name}_housing" pos="{fv(p0)}" quat="{fv(q0)}">\n  {housing_xml}\n  {tt_xml}\n  {door_xml}\n  '
           + "\n  ".join(key_xml) + "\n</body>")
    ic = np.array([(x0 + x1) / 2, cd / 2, (zf + H - t) / 2])
    ents = {f"{name}_housing": [f"{name}_housing"], f"{name}_turntable": [f"{name}_turntable"], name: [name]}
    for k in keys:
        ents[f"{name}_btn_{k}"] = [f"{name}_btn_{k}"]
    const = {
        "entity": name, "kind": "microwave", "housing_entity": f"{name}_housing",
        "turntable_entity": f"{name}_turntable",
        "parts": [name, f"{name}_turntable"] + [f"{name}_btn_{k}" for k in keys] + [f"{name}_housing"],
        "up_axis": [0, 0, 1],
        "door": {"entity": name, "joint": f"{name}_door_hinge", "units": "rad",
                 "range": [0.0, math.radians(float(d["max_open_deg"]))], "q_closed": 0.0,
                 "axis_world": [float(x) for x in R0 @ axis], "pivot_world": [float(x) for x in p0 + R0 @ pivot],
                 "width": dw, "height": dh, "thickness": dt,
                 "free_edge_local": [dw, 0.0, dh / 2], "mass": float(d["door_mass"]),
                 "latch_play_rad": math.radians(float(d["latch_play_deg"])), "pop_Nm": float(d["pop_Nm"]),
                 "pop_end_rad": math.radians(float(d["pop_end_deg"]))},
        "buttons": key_const,
        "cavity": {"centre_world": [float(x) for x in p0 + R0 @ ic], "half": [cw / 2, cd / 2, (H - t - zf) / 2],
                   "quat": [float(x) for x in q0], "opening_y_world": float((p0 + R0 @ np.array([0, 0, 0]))[1])},
        "turntable": {"centre_world": [float(x) for x in p0 + R0 @ tc], "radius": tr,
                      "top_z_world": float(p0[2] + tc[2] + tt / 2)},
        "housing": {"pos": [float(x) for x in p0], "quat": [float(x) for x in q0], "outer": [W, D, H]},
        "run_add_s": float(d["run_add_s"]),
        "params": {k: v for k, v in d.items() if k != "buttons"},
    }
    return ObjectParts(name=name, worldbody=xml, entities=ents, object_frames={name: name}, constants={name: const},
                       hooks=[MicrowaveHook(name, d, keys)])
