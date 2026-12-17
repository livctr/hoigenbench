"""Bench rig for the TV remote's power button and the TV's IR receiver (hoigenbench/sim/objects/remote.py, tv.py;
tasks/tv_remote). Rig only: a probe on a slide joint (gravity-compensated, actuated) stands in for a fingertip; the
remote is fixed to the world where a test needs it held. Nothing here is part of a policy run.

    .venv/bin/python -m hoigenbench.validation.remote_button_rig            # all checks -> results/tv_remote/task/
    .venv/bin/python -m hoigenbench.validation.remote_button_rig --quick    # fewer points (used by the tests)

Checks (each prints PASS / FAIL with the numbers):
  1. force-travel, displacement-controlled: the probe moves down 1.3 mm at 1 mm/s; the contact force on the button
     vs its depression against the dome curve (the design) and the sourced numbers (peak 1.8 +- 0.5 N at ~0.6 mm,
     snap ratio 40-60 %, contact near the bottom of a 1.1 mm stroke).
  2. force-controlled presses (the probe touches with 0.2 N, ramps to the press force in 0.1 s, holds it 0.6 s):
     1.0 N (a light resting touch) must not close the contact; 2.5, 4 and 7 N (2.5-3.9x the activation force people
     apply: Armstrong et al. 1994) must close it, exactly once each; plus a step of 7 N (an impact) counted once.
  3. weight: the free remote lying face up, face down (on its button) and on its side, 2 s each: the button must not
     close (face down it carries part of the 0.88 N weight).
  4. a 3 cm drop face down onto the table (descriptive: does an impact click it?).
  5. TV: the remote held at the seated hand position pointing at the receiver, the button pressed by the probe:
     toggles at 0 / 20 / 28 deg off the line to the receiver, not at 32 / 45 deg; not when a board blocks the line;
     three presses -> on, off, on (a toggle each).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from hoigenbench.sim.objects.base import BuildContext, build
from hoigenbench.sim.objects import remote as R, tv as TV  # noqa: F401  (register the builders)

TABLE_Z = 0.74
OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="100" '
          'ls_iterations="50" tolerance="1e-8" noslip_iterations="10"')            # as the task (scene.py + task.yaml)
OUT = Path(__file__).resolve().parents[2] / "results" / "tv_remote" / "task"


def _qz(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0, 0, math.sin(a)])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qaxis(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = math.radians(deg) / 2
    return np.array([math.cos(a), *(math.sin(a) * axis)])


class Rig:
    """Floor, a table top at 0.74 m, a remote (free, or fixed at a pose), optionally the TV, optionally a probe that
    presses the button along the remote's -z (a child of a fixed remote), and an optional blocking board."""

    def __init__(self, remote_pos=(0.0, 0.3, TABLE_Z), remote_quat=(1, 0, 0, 0), fixed=False, probe=None,
                 tv_pos=None, board=None, remote_params=None):
        import mujoco
        self.mj = mujoco
        ctx = BuildContext(table_top_z=TABLE_Z, pos=np.asarray(remote_pos, float), quat=np.asarray(remote_quat, float))
        self.rp = build("remote", "remote", dict(remote_params or {}), ctx)
        parts = [self.rp]
        if tv_pos is not None:
            parts.append(build("tv", "tv", {"remote": "remote"}, BuildContext(pos=np.asarray(tv_pos, float))))
        wb = self.rp.worldbody
        if fixed:
            wb = re.sub(r'<freejoint name="remote_free"/>', "", wb)
        self.c = self.rp.constants["remote"]
        if probe is not None:                                   # probe: "force" (motor) or "position"
            bc = np.asarray(self.c["button"]["centre"])
            self.probe_kind = probe
            probe_xml = (f'<body name="probe" pos="{bc[0]} {bc[1]} {bc[2] + 0.012}" gravcomp="1">'
                         f'<joint name="probe_slide" type="slide" axis="0 0 -1" range="-0.02 0.02" damping="0"/>'
                         f'<geom name="probe_tip" type="sphere" size="0.008" pos="0 0 -0.004" mass="0.01" '
                         f'condim="4" friction="1 0.01 0.001" contype="1" conaffinity="1" rgba="0.9 0.7 0.6 1"/>'
                         f'</body>')
            k = wb.rfind("</body>")                          # the probe is a child of the (fixed) remote
            wb = wb[:k] + probe_xml + wb[k:]
        board_xml = ""
        if board is not None:
            board_xml = (f'<geom name="board" type="box" pos="{board[0][0]} {board[0][1]} {board[0][2]}" '
                         f'size="{board[1][0]} {board[1][1]} {board[1][2]}" rgba="0.5 0.5 0.5 1"/>')
        acts = ""
        if probe == "force":
            acts = '<motor name="probe_motor" joint="probe_slide" gear="1" ctrllimited="true" ctrlrange="-20 20"/>'
        elif probe == "position":
            acts = ('<position name="probe_pos" joint="probe_slide" kp="20000" kv="200" ctrllimited="true" '
                    'ctrlrange="-0.02 0.02"/>')
        others = "".join(p.worldbody for p in parts[1:])
        self.xml = f"""<mujoco model="remote_rig">
  <compiler angle="radian" autolimits="true"/>
  <option {OPTION}/>
  <visual><global offwidth="1280" offheight="960"/><map znear="0.01"/></visual>
  <asset>{"".join(p.assets for p in parts)}</asset>
  <worldbody>
    <light pos="0.5 -0.8 2.5" dir="-0.2 0.4 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="0 0 0.05" condim="3" friction="1 0.005 0.0001"/>
    <body name="table" pos="0 0.4 {TABLE_Z - 0.015}">
      <geom name="table_top" type="box" size="0.6 0.4 0.015" condim="3" friction="1 0.005 0.0001"/>
    </body>
    {board_xml}
    {wb}
    {others}
  </worldbody>
  <contact>{'<exclude body1="remote" body2="remote_button"/>' if fixed else ""}</contact>
  <actuator>{acts}</actuator>
</mujoco>"""
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        self.hooks = [h for p in parts for h in p.hooks]
        for h in self.hooks:
            h.bind(m, d)
        for h in self.hooks:
            h.reset(m, d)
        self.qb = int(m.jnt_qposadr[m.joint("remote_button_slide").id])
        self.g_btn = m.geom("remote_button_cap").id
        self.g_probe = m.geom("probe_tip").id if probe is not None else -1

    def step(self, n=1, ctrl=None, record=None):
        m, d, mj = self.model, self.data, self.mj
        for _ in range(n):
            if ctrl is not None:
                d.ctrl[0] = ctrl(d.time) if callable(ctrl) else ctrl
            for h in self.hooks:
                h.before_step(m, d)
            mj.mj_step(m, d)
            for h in self.hooks:
                h.after_step(m, d)
            if record is not None:
                record.append((d.time, self.depth(), self.probe_force(), self.closed(), self.presses()))

    def depth(self):
        return float(self.data.qpos[self.qb])

    def closed(self):
        return bool(self.hooks[0].closed)

    def presses(self):
        return int(self.hooks[0].presses)

    def tv(self):
        return self.hooks[1] if len(self.hooks) > 1 else None

    def probe_force(self):
        """Normal force between the probe and the button this step."""
        m, d = self.model, self.data
        f6 = np.zeros(6)
        tot = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if {int(c.geom[0]), int(c.geom[1])} == {self.g_btn, self.g_probe} and c.efc_address >= 0:
                self.mj.mj_contactForce(m, d, i, f6)
                tot += f6[0]
        return tot

    def btn_force(self, other_geoms):
        m, d = self.model, self.data
        f6 = np.zeros(6)
        tot = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g = {int(c.geom[0]), int(c.geom[1])}
            if self.g_btn in g and (g - {self.g_btn}) & set(other_geoms) and c.efc_address >= 0:
                self.mj.mj_contactForce(m, d, i, f6)
                tot += f6[0]
        return tot


# ---- checks ---------------------------------------------------------------------------------------------------------
def check_curve(quick=False) -> dict:
    """1. force-travel. (a) static: the passive force MuJoCo applies to the button joint at rest at each depression
    (the hook's spring) equals the dome curve; (b) a probe moving down at 1 mm/s (position-servoed, contact-compliant
    like a fingertip): the force on the button vs its depression on the rise and the bottom-out, the peak, and the
    snap-through (a compliant pusher cannot hold the button inside the falling segment: it jumps, i.e. the click)."""
    import mujoco
    d = R.remote_dims({})
    rig = Rig(fixed=True, probe="position")
    m, dd = rig.model, rig.data
    dof = int(m.jnt_dofadr[m.joint("remote_button_slide").id])
    stat = []
    for q in np.linspace(0, d["travel"], 23):
        dd.qpos[rig.qb] = q
        dd.qvel[:] = 0
        rig.hooks[0].before_step(m, dd)
        mujoco.mj_forward(m, dd)
        stat.append((q, -float(dd.qfrc_passive[dof]), float(R.dome_force(q, d))))
    stat_err = max(abs(a - b) for _, a, b in stat)
    rig = Rig(fixed=True, probe="position")
    v = 0.001 if not quick else 0.004                        # m/s
    z_end = 0.004 + d["travel"] + 0.0002
    T = z_end / v
    rec = []
    rig.step(int(0.1 / 0.002), ctrl=0.0)
    t0 = rig.data.time
    rig.step(int((T + 0.2) / 0.002), ctrl=lambda t: min(max(t - t0, 0.0) * v, z_end), record=rec)
    a = np.array([(r[1], r[2]) for r in rec])
    q, F = a[:, 0], a[:, 1]
    touching = F > 0.01
    bins = np.linspace(0, d["travel"], 23)
    curve = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mm = touching & (q >= lo) & (q < hi)
        if mm.any():
            curve.append({"q_mm": 1e3 * float(q[mm].mean()), "F_N": float(F[mm].mean()),
                          "F_design_N": float(R.dome_force(q[mm].mean(), d)), "n": int(mm.sum())})
    pre = touching & (q < d["S2"])
    peak_i = int(np.argmax(np.where(pre, F, -1)))
    F1, q1 = float(F[peak_i]), float(q[peak_i])
    rise = [c for c in curve if 0.15 <= c["q_mm"] <= 0.9 * d["S1"] * 1e3]
    bottom = [c for c in curve if c["q_mm"] >= 1e3 * (d["S2"] + 0.03e-3)]
    rise_err = max(abs(c["F_N"] - c["F_design_N"]) for c in rise)
    bot_err = max(abs(c["F_N"] - c["F_design_N"]) for c in bottom) if bottom else float("nan")
    snap = (q > q1 + 0.02e-3) & (q < d["S2"]) & touching
    t_snap = float(snap.sum() * 0.002)
    closed_at = next((r[1] for r in rec if r[3]), None)
    ok = (stat_err <= 1e-6 and 1.3 <= F1 <= 2.3 and rise_err <= 0.15 and closed_at is not None and t_snap <= 0.12)
    return {"name": "force-travel (static + probe at %.0f mm/s)" % (v * 1e3), "pass": bool(ok),
            "static_max_err_N": stat_err, "peak_N": F1, "peak_at_mm": q1 * 1e3,
            "design": {"F0": d["F0"], "F1": d["F1"], "F2": d["F2"], "F3": d["F3"], "S1_mm": d["S1"] * 1e3,
                       "S2_mm": d["S2"] * 1e3, "travel_mm": d["travel"] * 1e3,
                       "snap_ratio": (d["F1"] - d["F2"]) / d["F1"]},
            "rise_max_err_N": rise_err, "bottom_max_err_N": bot_err, "snap_transit_s": t_snap,
            "closed_at_mm": None if closed_at is None else closed_at * 1e3, "curve": curve,
            "static": [{"q_mm": 1e3 * x, "F_mujoco_N": y, "F_design_N": z} for x, y, z in stat],
            "sourced": "N&H Technology silicone-keypad guide: actuation 180 +- 50 cN, stroke 1.1 +- 0.1 mm, snap ratio "
                       "50 +- 10 % (verified); Diamond HMI 2025: 125-150 g, snap 40-60 %, return 30-35 g (verified)"}


def check_force_presses(quick=False) -> dict:
    """2. force-controlled presses: 1.0 N must not close the contact; 2.5 / 4 / 7 N must, once each."""
    out = []
    for Fp in ((1.0, 2.5, 4.0, 7.0) if not quick else (1.0, 2.5, 7.0)):
        rig = Rig(fixed=True, probe="force")
        rec = []
        # approach: a small force brings the probe down (10 g at <= 0.1 m/s), then the press force for 0.5 s
        rig.step(int(0.05 / 0.002), ctrl=0.0)
        t0 = rig.data.time

        state = {"t_touch": None}

        def ctrl(t, Fp=Fp):                                  # approach with 0.2 N, then ramp to Fp over 0.1 s
            if state["t_touch"] is None and (rig.probe_force() > 0.05 or rig.depth() > 1e-5):
                state["t_touch"] = t
            if state["t_touch"] is None:
                return 0.2
            return 0.2 + (Fp - 0.2) * min(1.0, (t - state["t_touch"]) / 0.1)
        rig.step(int(0.8 / 0.002), ctrl=ctrl, record=rec)
        pk = max(r[2] for r in rec)
        dmax = max(r[1] for r in rec)
        n = rec[-1][4]
        expect = 0 if Fp < 1.5 else 1
        out.append({"F_N": Fp, "max_depth_mm": dmax * 1e3, "peak_contact_N": pk, "closures": n,
                    "pass": n == expect})
    rig = Rig(fixed=True, probe="force")                       # an impact: the full 7 N from the first touch
    rec = []
    rig.step(int(0.05 / 0.002), ctrl=0.0)
    rig.step(int(0.8 / 0.002), ctrl=lambda t: 0.2 if rig.probe_force() < 0.05 and rig.depth() < 1e-5 else 7.0,
             record=rec)
    out.append({"F_N": "7 (step)", "max_depth_mm": max(r[1] for r in rec) * 1e3,
                "peak_contact_N": max(r[2] for r in rec), "closures": rec[-1][4], "pass": rec[-1][4] == 1})
    return {"name": "force-controlled presses", "pass": all(o["pass"] for o in out), "presses": out}


def check_weight() -> dict:
    """3. the free remote resting on the table: face up, face down (on its button), on its side."""
    d = R.remote_dims({})
    cases = {
        "face up": ((0, 0.3, TABLE_Z), (1, 0, 0, 0)),
        # flipped about x: the button points down; drop from 1 mm above the button's contact with the table
        "face down": ((0, 0.3, TABLE_Z + d["height"] + d["button_proud"] + 0.001 - d["foot_proud"]),
                      _qaxis([1, 0, 0], 180)),
        "on its side": ((0, 0.3, TABLE_Z + d["width"] / 2 + 0.001 - d["foot_proud"]), _qaxis([1, 0, 0], 90)),
    }
    out = []
    for name, (pos, quat) in cases.items():
        rig = Rig(remote_pos=pos, remote_quat=quat)
        rec = []
        rig.step(int(2.0 / 0.002), record=rec)
        dmax = max(r[1] for r in rec)
        dend = rec[-1][1]
        tb = rig.btn_force([rig.model.geom("table_top").id])
        out.append({"case": name, "max_depth_mm": dmax * 1e3, "end_depth_mm": dend * 1e3,
                    "button_table_force_N": tb, "closures": rec[-1][4], "pass": rec[-1][4] == 0})
    return {"name": "the remote's own weight", "pass": all(o["pass"] for o in out), "cases": out,
            "weight_N": d["mass"] * 9.81}


def check_drop() -> dict:
    """4. a 3 cm drop face down (descriptive)."""
    d = R.remote_dims({})
    pos = (0, 0.3, TABLE_Z + d["height"] + d["button_proud"] + 0.03 - d["foot_proud"])
    rig = Rig(remote_pos=pos, remote_quat=_qaxis([1, 0, 0], 180))
    rec = []
    rig.step(int(1.0 / 0.002), record=rec)
    return {"name": "3 cm drop face down (descriptive)", "pass": True,
            "max_depth_mm": max(r[1] for r in rec) * 1e3, "closures": rec[-1][4]}


def _aim(rx_world, at, off_deg=0.0, axis="yaw"):
    """Quat of a remote at `at` whose +x points at rx_world, turned off_deg about world z (yaw) or about its own
    y axis (pitch)."""
    v = np.asarray(rx_world, float) - np.asarray(at, float)
    yaw = math.degrees(math.atan2(v[1], v[0]))
    pitch = math.degrees(math.atan2(-v[2], math.hypot(v[0], v[1])))
    if axis == "yaw":
        yaw += off_deg
    else:
        pitch += off_deg
    return _qmul(_qz(yaw), _qaxis([0, 1, 0], pitch))


def check_tv(quick=False) -> dict:
    """5. the TV: pointing cone, line of sight, toggling."""
    tv_pos = (0.0, 2.10, 0.0)
    tv_c = TV.build_tv("tv", {"remote": "remote"}, BuildContext(pos=np.asarray(tv_pos, float))).constants["tv"]
    rx = np.asarray(tv_c["receiver"]["point_world"])
    hand = np.array([0.15, 0.05, 0.92])                       # a seated right hand raised over the table
    out = []
    offs = [(0, "yaw", True), (20, "yaw", True), (28, "yaw", True), (32, "yaw", False), (45, "yaw", False),
            (-25, "pitch", True), (35, "pitch", False)]
    if quick:
        offs = [(0, "yaw", True), (28, "yaw", True), (32, "yaw", False)]
    for off, ax, expect in offs:
        q = _aim(rx, hand, off, ax)
        rig = Rig(remote_pos=hand, remote_quat=q, fixed=True, probe="force", tv_pos=tv_pos)
        rig.step(int(0.05 / 0.002), ctrl=0.0)
        rig.step(int(0.4 / 0.002), ctrl=3.0)
        tv = rig.tv()
        out.append({"off_deg": off, "axis": ax, "tv_on": tv.on, "last": tv.last, "pass": tv.on == expect})
    # blocked line of sight: a board 30 cm in front of the remote, across the line
    q = _aim(rx, hand)
    mid = hand + 0.3 * (rx - hand) / np.linalg.norm(rx - hand)
    rig = Rig(remote_pos=hand, remote_quat=q, fixed=True, probe="force", tv_pos=tv_pos,
              board=(mid, (0.15, 0.005, 0.15)))
    rig.step(int(0.05 / 0.002), ctrl=0.0)
    rig.step(int(0.4 / 0.002), ctrl=3.0)
    out.append({"case": "board blocks the line", "tv_on": rig.tv().on, "last": rig.tv().last,
                "pass": not rig.tv().on})
    # three presses -> on, off, on
    rig = Rig(remote_pos=hand, remote_quat=q, fixed=True, probe="force", tv_pos=tv_pos)
    states = []
    for k in range(3):
        rig.step(int(0.25 / 0.002), ctrl=3.0)
        states.append(rig.tv().on)
        rig.step(int(0.25 / 0.002), ctrl=-1.0)               # lift the probe: the dome re-arms
    out.append({"case": "three presses", "states": states, "toggles": rig.tv().toggles,
                "presses": rig.presses(), "pass": states == [True, False, True] and rig.tv().toggles == 3})
    return {"name": "TV: pointing cone, line of sight, toggle", "pass": all(o["pass"] for o in out), "cases": out,
            "receiver_world": rx.tolist(), "remote_at": hand.tolist(),
            "distance_m": float(np.linalg.norm(rx - hand))}


def plot_curve(res: dict, path: Path) -> None:
    """The force-travel curve as a small standalone SVG (no plotting library in the venv)."""
    d = R.remote_dims({})
    W, H, l, r, t, b = 520, 320, 56, 16, 16, 44
    xmax, ymax = d["travel"] * 1e3 + 0.05, 3.0
    X = lambda q: l + (W - l - r) * q / xmax
    Y = lambda F: t + (H - t - b) * (1 - F / ymax)
    qs = np.linspace(0, d["travel"], 120)
    design = " ".join(f"{X(q * 1e3):.1f},{Y(R.dome_force(q, d)):.1f}" for q in qs)
    pts = "".join(f'<circle cx="{X(p["q_mm"]):.1f}" cy="{Y(p["F_N"]):.1f}" r="2.6" fill="#1f5fa8"/>'
                  for p in res["curve"])
    ax = [f'<line x1="{l}" y1="{H - b}" x2="{W - r}" y2="{H - b}" stroke="#444"/>',
          f'<line x1="{l}" y1="{t}" x2="{l}" y2="{H - b}" stroke="#444"/>']
    for k in range(0, 13, 2):
        q = k / 10
        ax.append(f'<text x="{X(q):.1f}" y="{H - b + 14}" font-size="10" text-anchor="middle">{q:.1f}</text>')
    for F in (0, 1, 2, 3):
        ax.append(f'<text x="{l - 6}" y="{Y(F) + 3:.1f}" font-size="10" text-anchor="end">{F}</text>')
    band = f'<rect x="{l}" y="{Y(2.3):.1f}" width="{W - l - r}" height="{Y(1.3) - Y(2.3):.1f}" fill="#e9b44c" opacity="0.2"/>'
    s2 = f'<line x1="{X(d["S2"] * 1e3):.1f}" y1="{t}" x2="{X(d["S2"] * 1e3):.1f}" y2="{H - b}" stroke="#c0392b" stroke-dasharray="4 3"/>'
    leg = (f'<text x="{l + 8}" y="{t + 12}" font-size="10" fill="#666">grey line: design curve (remote.py); dots: simulated '
           f'1 mm/s probe press</text><text x="{l + 8}" y="{t + 25}" font-size="10" fill="#9a6b00">band: actuation force '
           f'1.8 +- 0.5 N (N&amp;H guide)</text><text x="{l + 8}" y="{t + 38}" font-size="10" fill="#c0392b">dashed: '
           f'contact closes (S2)</text>')
    lab = (f'<text x="{(W + l) / 2}" y="{H - 8}" font-size="11" text-anchor="middle">button depression (mm)</text>'
           f'<text x="14" y="{(H - b + t) / 2}" font-size="11" text-anchor="middle" '
           f'transform="rotate(-90 14 {(H - b + t) / 2})">force on the button (N)</text>')
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif">'
                    f'<rect width="100%" height="100%" fill="white"/>{band}{s2}{"".join(ax)}'
                    f'<polyline points="{design}" fill="none" stroke="#888" stroke-width="1.6"/>{pts}{leg}{lab}</svg>')


def check_reach() -> dict:
    """6. kinematic reach (the seated_reach machinery: the solved seated pose, kin.solve with the library's joint
    margin; arm only = class A, a moderate lean = B): (a) the right palm flat on the remote's top face at its start
    (palm down, fingers forward: the tilt-up pickup's start); (b) the hand at three raised pointing spots (palm-pad point
    at 0.15, 0.05, 0.92 m etc.), palm facing medially and up, its long axis toward the TV's receiver. The thumb on the
    button and the grasp closure are not checked here."""
    from hoigenbench.validation import seated_reach as SR
    from hoigenbench.skills.kin import TRUNK
    env, kin = SR.build_kin()
    q0 = kin.d.qpos.copy()
    trunk_q0 = kin.get(list(TRUNK))
    hp = SR.hand_points(kin)
    base_ko = {s_: kin.default_keep_outs(None, s_, table=False, objects=False) for s_ in ("R", "L")}
    boxes = SR.table()
    tv_c = TV.build_tv("tv", {"remote": "remote"}, BuildContext(pos=np.array([0.0, 2.10, 0.0]))).constants["tv"]
    rx = np.asarray(tv_c["receiver"]["point_world"])
    d = R.remote_dims({})
    top = (0.12, 0.17, TABLE_Z + d["foot_proud"] + d["height"])
    cs = [SR.Contact("palm_on_remote", "R", "palm", top, n=(0, 0, -1), f=(0, 1, 0), free=(-45, -20, 0, 20, 45),
                     touch=("table",), note="palm on the remote's top face at the start (tilt-up pickup start)")]
    for k, p in enumerate(((0.15, 0.05, 0.92), (0.20, 0.10, 0.95), (0.10, 0.00, 0.88))):
        t = rx - np.asarray(p)
        # the remote lies diagonally in the palm (like a screwdriver), so the hand frame, not a hammer-style handle,
        # is the check: palm facing medially and up (thumb up), the hand's long axis toward the TV, turned -45..45 deg
        # about the palm normal (the diagonal) and tilted +-20 / 40 deg by the candidate generator
        cs.append(SR.Contact(f"point_{k}", "R", "palm", p, n=(-1, 0, 0.4), f=tuple(t / np.linalg.norm(t)),
                             free=(-45, -20, 0, 20, 45), note="hand holding the remote, its long axis at the TV"))
    out = []
    for c in cs:
        rec = SR.solve_contact(kin, hp, c, boxes, base_ko, q0, trunk_q0)
        rec.pop("_qpos", None)
        out.append(rec)
        kin.d.qpos[:] = q0
        kin._fk()
    return {"name": "kinematic reach (seated_reach machinery)", "pass": all(r["class"] in ("A", "B") for r in out),
            "contacts": out, "shoulder_R": kin.shoulder("R").tolist()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--reach", action="store_true", help="only the kinematic reach check (6)")
    a = ap.parse_args(argv)
    if a.reach:
        r = check_reach()
        print(("PASS " if r["pass"] else "FAIL ") + r["name"])
        for c in r["contacts"]:
            print("  ", c["cid"], c["class"], c.get("shoulder_dist_m"), c.get("arm_only"))
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "reach_check.json").write_text(json.dumps(r, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        return 0 if r["pass"] else 1
    res = [check_curve(a.quick), check_force_presses(a.quick), check_weight(), check_drop(), check_tv(a.quick)]
    for r in res:
        print(("PASS " if r["pass"] else "FAIL ") + r["name"])
        print("   " + json.dumps({k: v for k, v in r.items() if k not in ("name", "pass", "curve")}, default=str)[:900])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("button_rig_quick.json" if a.quick else "button_rig.json")).write_text(json.dumps(res, indent=1, default=str))
    if not a.quick:
        plot_curve(res[0], out / "button_force_travel.svg")
    return 0 if all(r["pass"] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
