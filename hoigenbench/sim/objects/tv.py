"""`tv`: a 55-inch flat TV on a pedestal, standing on a low media console, with an infrared remote-control receiver
(ADL-096, tasks/tv_remote). Static (no joints): furniture-like, fixed to the world.

Geometry (TV frame: origin on the floor under the centre of the screen's front face, z up; the screen faces -y_local,
i.e. toward the subject when yaw = 0):
  * screen: 55-inch 16:9, 1.218 x 0.685 m (computed from the diagonal), centre `screen_centre_z` 1.07 m above the
    floor (CE Pro, N. Boever 2023-04-20, quoting MantelMount: "around 42 inches from the ground to the centre of the
    screen"; trade press, verified; a seated eye is ~1.14-1.25 m high: NC State Ergonomics Center summary of ANSUR II,
    verified secondary), a 10 mm bezel, the panel 60 mm deep (descriptive);
  * pedestal: a 0.40 x 0.25 x 0.02 m foot and a neck from the console top to the panel (descriptive);
  * console: `console` = width 1.40 x depth 0.40 x height 0.50 m, its front 0.10 m in front of the screen plane
    (descriptive: no typical stand height was found);
  * IR receiver: a small dark window at the bottom bezel's centre (a common place), facing out of the screen.
Every geom is a visible, static collider (contype 1 / conaffinity 1, furniture contact); nothing reaches it in the
task.

Mechanism (TVHook, an object-internal state machine; it moves nothing):
  * The TV watches the remote named by `remote` (default "remote"; hoigenbench.sim.objects.remote). When the remote's
    power-button contact closes as a new press (remote.PressDetector: depression >= CONTACT_FRAC x travel, re-armed
    once back above RELEASE_FRAC x travel for 30 ms: one press = one command), the remote "sends" if, at that physics step:
      (a) the remote's front axis points at the receiver within `cone_deg` = 30 deg (the angle between the remote's
          +x axis at its IR window and the line to the receiver; chosen: TV manuals give the operating angle as
          30 deg about the SENSOR, e.g. Pioneer KRP-600A manual p. 23 "within 30 degrees", verified; a typical IR LED
          has a +-17 deg half-intensity beam, Vishay TSAL6200 datasheet doc. 81010, verified);
      (b) the remote is within `rx_cone_deg` = 30 deg of the receiver's axis, seen from the receiver (the manuals'
          "angle relative to the sensor"; the receiver module's half-range angle is +-45 deg, Vishay TSOP382 doc.
          82491, verified) and within `range_m` = 7 m (the manuals' range, verified in two);
      (c) nothing blocks the straight line from the IR window to the receiver (mj_ray over all geoms except the
          remote's own case, e.g. a hand cupped over the front end or the table edge).
    A received power command toggles the TV (real remotes send a power TOGGLE; a second press turns it off again).
  * The screen lights at once (no boot delay: a simplification) by switching the screen geom's colour and its
    material's emission (visual model fields only; snapshotted).
Logged: entity `<name>` (all TV, console geoms), object frame `<name>`; obs / log extra `<name>_on` (0/1: the
screen is lit, what a person sees), `<name>_toggles` (power commands received). Constants (object frame and world):
screen {centre, width, height, normal}, receiver {point, normal}, cone_deg, rx_cone_deg, range_m, remote.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv, quat_to_mat
from .remote import CONTACT_FRAC, RELEASE_FRAC, PressDetector

DEFAULTS: dict[str, Any] = {
    "diagonal_in": 55.0, "aspect": [16, 9], "bezel": 0.010, "panel_depth": 0.060,
    "screen_centre_z": 1.07,
    "console": [1.40, 0.40, 0.50], "console_front": 0.10,          # width, depth, height; its front ahead of the screen
    "foot": [0.40, 0.25, 0.02],
    "remote": "remote", "cone_deg": 30.0, "rx_cone_deg": 30.0, "range_m": 7.0, "line_of_sight": True,
    "start_on": False,
    "rgba_panel": (0.06, 0.06, 0.07, 1.0), "rgba_off": (0.02, 0.02, 0.025, 1.0), "rgba_on": (0.25, 0.50, 0.90, 1.0),
    "rgba_console": (0.42, 0.30, 0.20, 1.0), "rgba_receiver": (0.15, 0.02, 0.02, 1.0),
    "emission_on": 0.35,
    # an extra camera for renders (descriptive): over the subject's right shoulder, the remote, the hand and the TV
    "camera": {"pos": [0.75, -1.05, 1.55], "target": [0.0, 1.25, 0.85], "fovy": 50},
}
FURN = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'


def tv_dims(params: dict | None) -> dict:
    p = {**DEFAULTS, **(params or {})}
    diag = float(p["diagonal_in"]) * 0.0254
    a, b = (float(x) for x in p["aspect"])
    W = diag * a / math.hypot(a, b)
    H = diag * b / math.hypot(a, b)
    d = dict(p)
    d.update(W=W, H=H, diag=diag)
    zc = float(p["screen_centre_z"])
    bz = float(p["bezel"])
    d["panel_z0"] = zc - H / 2 - bz
    d["panel_z1"] = zc + H / 2 + bz
    d["receiver"] = np.array([0.0, -0.001, d["panel_z0"] + bz / 2])            # on the bottom bezel's front
    d["screen_centre"] = np.array([0.0, 0.0, zc])
    return d


class TVHook(Hook):
    """Power state of the TV: toggled by a remote's power-button closure when the IR geometry allows it."""

    def __init__(self, name: str, d: dict):
        self.name, self.d = name, d
        self.remote = str(d["remote"])
        self.on = bool(d["start_on"])
        self.toggles = 0
        self.det = None                # the remote's press detector (remote.PressDetector), made at bind
        self.last = None               # the last press's IR geometry (diagnostics: get_state only, not in obs)

    def bind(self, model, data) -> None:
        import mujoco
        nid = lambda t, n: mujoco.mj_name2id(model, t, n)
        self.jid = nid(mujoco.mjtObj.mjOBJ_JOINT, f"{self.remote}_button_slide")
        self.ok = self.jid >= 0
        self.g_screen = nid(mujoco.mjtObj.mjOBJ_GEOM, f"{self.name}_screen")
        self.mat = nid(mujoco.mjtObj.mjOBJ_MATERIAL, f"{self.name}_screen_mat")
        self.s_rx = nid(mujoco.mjtObj.mjOBJ_SITE, f"{self.name}_ir_receiver")
        if not self.ok:
            return
        self.qadr = int(model.jnt_qposadr[self.jid])
        self.travel = float(model.jnt_range[self.jid, 1])
        self.det = PressDetector(CONTACT_FRAC * self.travel, RELEASE_FRAC * self.travel)
        self.s_tx = nid(mujoco.mjtObj.mjOBJ_SITE, f"{self.remote}_ir_emitter")
        self.b_remote = nid(mujoco.mjtObj.mjOBJ_BODY, self.remote)

    def _show(self, model) -> None:
        if self.g_screen >= 0:
            model.geom_rgba[self.g_screen] = self.d["rgba_on"] if self.on else self.d["rgba_off"]
        if self.mat >= 0:
            model.mat_emission[self.mat] = float(self.d["emission_on"]) if self.on else 0.0

    def reset(self, model, data) -> None:
        self.on = bool(self.d["start_on"])
        self.toggles = 0
        self.last = None
        if self.ok:
            self.det.reset(float(data.qpos[self.qadr]), float(data.time))
        self._show(model)

    def ir_check(self, model, data) -> dict:
        """The IR geometry now: angles (deg), distance, line of sight, and whether a command would be received."""
        import mujoco
        e = data.site_xpos[self.s_tx].copy()
        a = data.site_xmat[self.s_tx].reshape(3, 3)[:, 0].copy()
        r = data.site_xpos[self.s_rx].copy()
        n = data.site_xmat[self.s_rx].reshape(3, 3)[:, 2].copy()
        v = r - e
        dist = float(np.linalg.norm(v))
        u = v / max(dist, 1e-9)
        ang_tx = math.degrees(math.acos(float(np.clip(a @ u, -1.0, 1.0))))
        ang_rx = math.degrees(math.acos(float(np.clip(n @ -u, -1.0, 1.0))))
        los, hit = True, -1
        if self.d["line_of_sight"]:
            gid = np.zeros(1, np.int32)
            x = mujoco.mj_ray(model, data, e, u, None, 1, self.b_remote, gid)
            hit = int(gid[0])
            if x >= 0 and x < dist - 0.005:
                hb = int(model.geom_bodyid[hit]) if hit >= 0 else -1
                los = hb >= 0 and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, hb) == self.name
        ok = (ang_tx <= self.d["cone_deg"] and ang_rx <= self.d["rx_cone_deg"] and dist <= self.d["range_m"] and los)
        return {"ang_tx_deg": ang_tx, "ang_rx_deg": ang_rx, "dist_m": dist, "los": bool(los), "hit_geom": hit,
                "ok": bool(ok)}

    def after_step(self, model, data) -> None:
        if not self.ok:
            return
        if self.det.update(float(data.qpos[self.qadr]), float(data.time)):
            chk = self.ir_check(model, data)
            self.last = {"t": float(data.time), **chk}
            if chk["ok"]:
                self.on = not self.on
                self.toggles += 1
                self._show(model)

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_on": float(self.on), f"{self.name}_toggles": float(self.toggles)}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"on": bool(self.on), "toggles": int(self.toggles),
                "det": None if self.det is None else self.det.get_state(),
                "last": None if self.last is None else {k: (float(v) if isinstance(v, (int, float)) and
                                                            not isinstance(v, bool) else v)
                                                        for k, v in self.last.items()}}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self.on = bool(state.get("on", False))
        self.toggles = int(state.get("toggles", 0))
        if self.det is not None and state.get("det") is not None:
            self.det.set_state(state["det"])
        self.last = state.get("last")
        self._show(model)


def _xyaxes(pos, target) -> np.ndarray:
    f_ = np.asarray(target, float) - np.asarray(pos, float)
    f_ /= np.linalg.norm(f_)
    x = np.cross(f_, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.concatenate([x, np.cross(x, f_)])


def _box(name, centre, half, rgba, extra="") -> str:
    return (f'<geom name="{name}" type="box" pos="{fv(centre)}" size="{fv(half)}" rgba="{fv(rgba)}" {FURN} '
            f'{extra}/>')


@register("tv")
def build_tv(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = tv_dims(params)
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    W, H, bz, pd = d["W"], d["H"], float(d["bezel"]), float(d["panel_depth"])
    z0, z1 = d["panel_z0"], d["panel_z1"]
    cw, cdp, ch = (float(x) for x in d["console"])
    cf = float(d["console_front"])
    fw, fdp, fh = (float(x) for x in d["foot"])
    geoms = [
        _box(f"{name}_console", (0, -cf + cdp / 2, ch / 2), (cw / 2, cdp / 2, ch / 2), d["rgba_console"]),
        _box(f"{name}_foot", (0, pd / 2 + 0.02, ch + fh / 2), (fw / 2, fdp / 2, fh / 2), d["rgba_panel"]),
        _box(f"{name}_neck", (0, pd + 0.016, (ch + fh + z0 + 0.15) / 2), (0.04, 0.015, (z0 + 0.15 - ch - fh) / 2),
             d["rgba_panel"]),
        _box(f"{name}_panel", (0, pd / 2 + 0.001, (z0 + z1) / 2), (W / 2 + bz, pd / 2, (z1 - z0) / 2),
             d["rgba_panel"]),
        # the screen: a 1 mm plate on the panel's front (visual + collider like the rest)
        f'<geom name="{name}_screen" type="box" pos="{fv((0, 0.0005, d["screen_centre_z"]))}" '
        f'size="{fv((W / 2, 0.0005, H / 2))}" material="{name}_screen_mat" rgba="{fv(d["rgba_off"])}" {FURN}/>',
        f'<geom name="{name}_receiver" type="box" pos="{fv(d["receiver"] + [0, 0.00125, 0])}" '
        f'size="0.008 0.00075 0.003" rgba="{fv(d["rgba_receiver"])}" {FURN}/>',
    ]
    rx = d["receiver"] + np.array([0.0, -0.0015, 0.0])
    # the receiver site: its z axis = the receiver's axis, out of the screen (-y_local)
    site = f'<site name="{name}_ir_receiver" pos="{fv(rx)}" xyaxes="1 0 0 0 0 1" size="0.004" rgba="1 0 0 0" group="5"/>'
    assets = f'<material name="{name}_screen_mat" rgba="1 1 1 1" emission="0" specular="0.4" shininess="0.6"/>'
    xml = f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  ' + "\n  ".join(geoms) + f"\n  {site}\n</body>"
    cam = d.get("camera")
    if cam:                                  # world-frame camera (a child of the world, not of the TV)
        xml += (f'\n<camera name="cam_{name}" pos="{fv(cam["pos"])}" xyaxes="{fv(_xyaxes(cam["pos"], cam["target"]))}" '
                f'fovy="{f(cam["fovy"])}"/>')
    R = quat_to_mat(quat)
    to_w = lambda p: (R @ np.asarray(p, float) + pos).tolist()
    n_loc = np.array([0.0, -1.0, 0.0])
    const = {
        "entity": name, "kind": "tv", "diagonal_m": d["diag"],
        "screen": {"centre": d["screen_centre"].tolist(), "width": W, "height": H, "normal": n_loc.tolist(),
                   "centre_world": to_w(d["screen_centre"]), "normal_world": (R @ n_loc).tolist()},
        "receiver": {"point": rx.tolist(), "normal": n_loc.tolist(), "point_world": to_w(rx),
                     "normal_world": (R @ n_loc).tolist(), "site": f"{name}_ir_receiver"},
        "cone_deg": float(d["cone_deg"]), "rx_cone_deg": float(d["rx_cone_deg"]), "range_m": float(d["range_m"]),
        "line_of_sight": bool(d["line_of_sight"]), "remote": str(d["remote"]), "start_on": bool(d["start_on"]),
        "console": {"width": cw, "depth": cdp, "height": ch, "front_y": -cf},
    }
    return ObjectParts(name=name, assets=assets, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const}, hooks=[TVHook(name, d)])
