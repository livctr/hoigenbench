"""`drying_airer` (ADL-069 "Hang a wet shirt on a drying rack", tasks/hang_wet_shirt): a
floor-standing clothes airer whose one wing folds up for storage and opens by swinging down to horizontal, where it
rests on its stop. Rigid; builds on MuJoCo 3.14. Replaces an earlier counter-top folding rack design (that frame lay inside
the standing body or beyond its reach).

    - {name: rack, type: drying_airer, pos: [x, y, 0.0], params: {}}      # pos = the floor point under the hinge's middle

What moves, only by contact and gravity: the WING, on a hinge along y at the top of two posts (HINGE_Z). Joint q (rad):
q = Q_CLOSED (-5 deg) = folded up, leaning 5 deg past vertical towards -x onto its lower stop (gravity holds it);
q = Q_OPEN (90 deg) = horizontal towards +x, resting on its upper stop (gravity holds it: "standing open" needs no
latch). The stops are the joint's range limits. Hinge friction and damping only; no hook moves anything (the hook only
logs extra/<name>_q).
Logged object frame `<name>` = the wing: origin on the hinge axis at the wing's middle, z along the wing (away from the
hinge), y along the hinge. Constants: `rungs_local` (end points in the wing frame), rung_radius, q_open, q_closed,
hinge (world point and axis), wing_len, wing_depth. Entities: `<name>` (the wing), `<name>_frame` (posts and feet).

Numbers: rungs 12.7 mm dowels (Madison Mill drying rack, doitbest 615129, V); hinge
height 1.00 m, wing 0.45 x 0.50 m with 4 rungs, wing mass 0.6 kg, hinge friction 0.3 N m and damping 0.5 N m s/rad:
estimate (the class of gull-wing floor airers; no datasheet found).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

HINGE_Z = 1.00                # estimate: hinge height of a gull-wing airer's wing
WING_LEN, WING_DEPTH = 0.45, 0.50     # estimate: wing length (from the hinge) and depth (along the hinge)
RUNG_D = (0.11, 0.22, 0.33, 0.44)     # estimate: rung distances from the hinge
RUNG_R = 0.00635              # V-cit: 1/2 in dowels
RAIL = 0.012                  # estimate: half-size of the wing's side rails (24 mm square)
M_WING = 0.6                  # estimate
Q_CLOSED, Q_OPEN = math.radians(-5.0), math.radians(90.0)
FRICTION, DAMPING = 0.3, 0.5  # estimate: N m, N m s/rad
POST = 0.015                  # estimate: post half-size
PROP = 'condim="3" friction="0.5 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"'
RGBA_W, RGBA_F = "0.80 0.70 0.52 1", "0.55 0.55 0.58 1"


class AirerHook(Hook):
    """Logs extra/<name>_q (the wing's hinge angle, rad). Reads only that joint; acts on nothing."""

    def __init__(self, name: str):
        self.name, self.adr = name, -1

    def bind(self, model, data) -> None:
        import mujoco
        self.adr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_hinge")])

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_q": float(data.qpos[self.adr])}


def rungs_local() -> list[dict]:
    return [{"a": [0.0, -WING_DEPTH / 2, d], "b": [0.0, WING_DEPTH / 2, d]} for d in RUNG_D]


@register("drying_airer")
def build_drying_airer(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    if (params or {}).get("layout") == "arm":       # 2026-12-13, opt-in; the default wing airer below is unchanged
        return _build_arm_airer(name, params, ctx)
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    hz = HINGE_Z
    yo = WING_DEPTH / 2 + RAIL + POST + 0.004          # posts just outside the wing's rails
    frame = [f'<geom name="{name}_post{k}" type="box" size="{f(POST)} {f(POST)} {f(hz / 2)}" pos="0 {f(s * yo)} {f(hz / 2)}" '
             f'{PROP} rgba="{RGBA_F}"/>' for k, s in enumerate((-1, 1))]
    frame += [f'<geom name="{name}_foot{k}" type="box" size="0.30 {f(POST)} {f(POST)}" pos="0.08 {f(s * yo)} {f(POST)}" '
              f'{PROP} rgba="{RGBA_F}"/>' for k, s in enumerate((-1, 1))]
    frame.append(f'<geom name="{name}_pin" type="cylinder" size="0.006 {f(yo)}" pos="0 0 {f(hz)}" quat="0.70711 0.70711 0 0" '
                 f'contype="0" conaffinity="0" rgba="{RGBA_F}"/>')
    wing = [f'<geom name="{name}_rail{k}" type="box" size="{f(RAIL)} {f(RAIL)} {f(WING_LEN / 2)}" '
            f'pos="0 {f(s * (WING_DEPTH / 2 + RAIL))} {f(WING_LEN / 2)}" {PROP} rgba="{RGBA_W}"/>' for k, s in enumerate((-1, 1))]
    # rungs are CYLINDERS between the rails (2026-11-15; were capsules): a cloth flex meets a capsule only at its
    # vertices and falls through a 6.35 mm one, while a cylinder collides with its triangles (cloth screen). Same end
    # points; the only user is
    # hang_wet_shirt.
    for k, d in enumerate(RUNG_D):
        wing.append(f'<geom name="{name}_rung{k}" type="cylinder" size="{f(RUNG_R)}" fromto="0 {f(-WING_DEPTH / 2)} {f(d)} 0 '
                    f'{f(WING_DEPTH / 2)} {f(d)}" {PROP} rgba="{RGBA_W}"/>')
    I = (M_WING * WING_LEN ** 2 / 3, M_WING * WING_LEN ** 2 / 3, M_WING * WING_DEPTH ** 2 / 12)
    xml = "\n".join(
        [f'<body name="{name}_frame" pos="{fv(pos)}">'] + ["  " + g for g in frame] +
        [f'  <body name="{name}" pos="0 0 {f(hz)}">',
         f'    <joint name="{name}_hinge" type="hinge" axis="0 1 0" limited="true" range="{f(Q_CLOSED)} {f(Q_OPEN)}" '
         f'frictionloss="{f(FRICTION)}" damping="{f(DAMPING)}" solreflimit="0.004 1" solimplimit="0.99 0.999 0.001"/>',
         f'    <inertial pos="0 0 {f(WING_LEN / 2)}" mass="{f(M_WING)}" diaginertia="{fv(I)}"/>']
        + ["    " + g for g in wing] + ['  </body>', '</body>'])
    const = {"kind": "airer", "entity": name, "parts": [f"{name}_frame"], "rungs_local": rungs_local(),
             "rung_radius": RUNG_R, "q_open": Q_OPEN, "q_closed": Q_CLOSED, "wing_len": WING_LEN,
             "wing_depth": WING_DEPTH, "hinge": {"point": [float(pos[0]), float(pos[1]), float(pos[2] + hz)],
                                                  "axis": [0.0, 1.0, 0.0]},
             "joint": {"name": f"{name}_hinge", "unit": "rad", "q_key": f"{name}_q"}}
    return ObjectParts(name=name, worldbody=xml, contact=f'<exclude body1="{name}_frame" body2="{name}"/>',
                       entities={name: [name], f"{name}_frame": [f"{name}_frame"]}, object_frames={name: name},
                       constants={name: const}, hooks=[AirerHook(name)],
                       init_qpos={f"{name}_hinge": [Q_CLOSED]})


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qrotv(q, v):
    qv = np.array([0.0, *v])
    qc = np.array([q[0], -q[1], -q[2], -q[3]])
    return _qmul(_qmul(q, qv), qc)[1:]


def _build_arm_airer(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """`layout: arm` (2026-12-13, hang_wet_shirt v3; opt-in): a pole airer with ONE fold-down arm. A post on a base
    plate; the arm (a round tube, the only rung) is hinged at the post's top about the frame's y axis, folded UP for storage
    (q_closed = -5 deg: leaning 5 deg past vertical onto its lower stop) and swings DOWN towards the frame's +x to horizontal
    (q_open = 90 deg), where it rests on its stop by gravity (the joint's range limits, as the wing). The rung therefore
    runs ALONG the arm (the wing airer's rungs run parallel to the hinge). The frame honours the scene yaw (ctx.quat).
    Same logged frame (`<name>` = the arm, origin on the hinge, z along the arm), hook (extra/<name>_q) and constants as
    the wing airer, plus `open_dir` (world unit vector of the arm when open) for the rubric's pose re-check.
    Params: hinge_z (0.90), arm_len (0.72), rung_r (0.011), arm_mass (0.35), friction (0.3 N m), damping (0.5 N m s/rad),
    base ([half x, half y, x offset] = [0.16, 0.10, 0.06])."""
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    hz = float(params.get("hinge_z", 0.90))
    L = float(params.get("arm_len", 0.72))
    r = float(params.get("rung_r", 0.011))
    m = float(params.get("arm_mass", 0.35))
    fr, dm = float(params.get("friction", FRICTION)), float(params.get("damping", DAMPING))
    bx, by, bo = (float(v) for v in params.get("base", (0.16, 0.10, 0.06)))
    a0 = 0.03                                          # the tube starts 3 cm from the hinge axis (clear of the post's top)
    frame = [f'<geom name="{name}_post0" type="box" size="{f(POST)} {f(POST)} {f(hz / 2)}" pos="0 0 {f(hz / 2)}" '
             f'{PROP} rgba="{RGBA_F}"/>',
             f'<geom name="{name}_foot0" type="box" size="{f(bx)} {f(by)} 0.008" pos="{f(bo)} 0 0.008" {PROP} '
             f'rgba="{RGBA_F}"/>']
    wing = [f'<geom name="{name}_rung0" type="cylinder" size="{f(r)}" fromto="0 0 {f(a0)} 0 0 {f(L)}" {PROP} '
            f'rgba="{RGBA_W}"/>']
    I = (m * L ** 2 / 12, m * L ** 2 / 12, 0.5 * m * r ** 2)
    xml = "\n".join(
        [f'<body name="{name}_frame" pos="{fv(pos)}" quat="{fv(quat)}">'] + ["  " + g for g in frame] +
        [f'  <body name="{name}" pos="0 0 {f(hz)}">',
         f'    <joint name="{name}_hinge" type="hinge" axis="0 1 0" limited="true" range="{f(Q_CLOSED)} {f(Q_OPEN)}" '
         f'frictionloss="{f(fr)}" damping="{f(dm)}" solreflimit="0.004 1" solimplimit="0.99 0.999 0.001"/>',
         f'    <inertial pos="0 0 {f((a0 + L) / 2)}" mass="{f(m)}" diaginertia="{fv(I)}"/>']
        + ["    " + g for g in wing] + ['  </body>', '</body>'])
    open_dir = _qrotv(quat, np.array([math.sin(Q_OPEN), 0.0, math.cos(Q_OPEN)]))
    axis_w = _qrotv(quat, np.array([0.0, 1.0, 0.0]))
    const = {"kind": "airer", "layout": "arm", "entity": name, "parts": [f"{name}_frame"],
             "rungs_local": [{"a": [0.0, 0.0, a0], "b": [0.0, 0.0, L]}], "rung_radius": r, "q_open": Q_OPEN,
             "q_closed": Q_CLOSED, "wing_len": L, "wing_depth": 2 * r, "arm_len": L, "arm_mass": m,
             "open_dir": [float(v) for v in open_dir], "yaw_quat": [float(v) for v in quat],
             "hinge": {"point": [float(pos[0]), float(pos[1]), float(pos[2] + hz)], "axis": [float(v) for v in axis_w]},
             "joint": {"name": f"{name}_hinge", "unit": "rad", "q_key": f"{name}_q"}}
    if params.get("arena_mb"):                         # scene.py's opt-in arena request: the scene's cloth lies flat on
        const["arena_mb"] = float(params["arena_mb"])  # a top next to the body's hands (2442 contacts at the two-hand pick)
    return ObjectParts(name=name, worldbody=xml, contact=f'<exclude body1="{name}_frame" body2="{name}"/>',
                       entities={name: [name], f"{name}_frame": [f"{name}_frame"]}, object_frames={name: name},
                       constants={name: const}, hooks=[AirerHook(name)],
                       init_qpos={f"{name}_hinge": [Q_CLOSED]})
