"""Shared helpers of the whole-body builders: room_door, patio_slider, refrigerator, dishwasher,
wall_cabinet, dining_chair, sweep_set, bathtub, laundry_pair, bed.

Not a builder (leading underscore: scene.py's discovery skips it). It reuses the fixture conventions
(hoigenbench/sim/objects/fixtures.py) so that every operable part of an appliance is published like a fixture:
a logged object frame on its HANDLE, constants {kind: "fixture", handle, joint, handle_pose0, mount, moving, parts,
model, refs}, and its joint displacement in obs / log extra `<name>_q` through the fixtures' FixtureHook (the same nonlinear
force models: magnetic catch, self-closing hinge, detents, soft-close). The handle family (grasp_by_fixture) and
fixtures.handle_pose_at / joint_q_from_pose therefore work on them unchanged.

Frames: the builder's pos / quat is the MOUNT frame (origin on the floor under the middle of the appliance's FRONT
face, x to the subject's right, y away from the subject (into the appliance), z up), as the fixtures but on the
floor instead of a table top. Every moving part lives inside the mount's body tree (fixed to the world): MuJoCo's
parent-child filter removes the mount-part contacts; parts collide with the body and the props.
"""
from __future__ import annotations

import math

import numpy as np

from ._geom import f, fv, quat_to_mat
from .fixtures import (MOUNT_CONTACT, PROP_CONTACT, STOP_SOLIMP, STOP_SOLREF, FixtureHook, _frame, _mat_quat,
                       _rot)

__all__ = ["MOUNT_CONTACT", "PROP_CONTACT", "STOP_SOLREF", "STOP_SOLIMP", "FixtureHook", "_frame", "_mat_quat",
           "_rot", "box", "joint_xml", "mount_pose", "fixture_part", "f", "fv", "quat_to_mat", "WHITE", "STEEL",
           "GLASS", "WOOD", "DARK", "FLOOR_PAIR"]

WHITE = "0.93 0.93 0.91 1"
STEEL = "0.72 0.73 0.75 1"
GLASS = "0.70 0.85 0.92 0.35"
WOOD = "0.66 0.50 0.34 1"
DARK = "0.20 0.20 0.22 1"


def box(name: str, c, h, attrs: str = MOUNT_CONTACT, rgba: str = WHITE, mass: float | None = None) -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{rgba}" {attrs}{m}/>'


def cyl(name: str, a, b, r: float, attrs: str = PROP_CONTACT, rgba: str = STEEL, mass: float | None = None) -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return f'<geom name="{name}" type="cylinder" fromto="{fv(a)} {fv(b)}" size="{f(r)}" rgba="{rgba}" {attrs}{m}/>'


def capsule(name: str, a, b, r: float, attrs: str = PROP_CONTACT, rgba: str = STEEL, mass: float | None = None) -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return f'<geom name="{name}" type="capsule" fromto="{fv(a)} {fv(b)}" size="{f(r)}" rgba="{rgba}" {attrs}{m}/>'


def joint_xml(name, jtype, axis, rng, frictionloss, damping, stiffness=0.0, springref=0.0, armature=0.0) -> str:
    """K's _joint_xml (stiff end stops) for any joint."""
    return (f'<joint name="{name}" type="{jtype}" axis="{fv(axis)}" range="{fv(rng)}" limited="true" '
            f'frictionloss="{f(frictionloss)}" damping="{f(damping)}" stiffness="{f(stiffness)}" '
            f'springref="{f(springref)}" armature="{f(armature)}" solreflimit="{STOP_SOLREF}" '
            f'solimplimit="{STOP_SOLIMP}"/>')


def mount_pose(ctx) -> tuple[np.ndarray, np.ndarray]:
    p = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float).copy()
    q = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    return p, q / np.linalg.norm(q)


def fixture_part(name: str, kind: str, p0, q0, *, handle_body: str, handle_pose_mount, handle: dict, joint: dict,
                 moving_entity: str, moving_mass: float, mount_entity: str, mount_box_local, model: dict | None = None,
                 refs=(), k_real: float = 0.0, ref_real: float = 0.0, handle_mass: float = 0.3,
                 extra_parts=()) -> tuple[dict, FixtureHook]:
    """K-style constants + hook for one operable part of a multi-part appliance.

    handle_pose_mount: (pos (3,), R (3x3)) of the handle frame in the MOUNT frame at q = 0 (z along the grasp axis).
    joint: {name, type hinge|slide, range, units, frictionloss, damping, stiffness, axis_mount, pivot_mount (hinge),
            ...}; axis_mount / pivot_mount are in the mount frame."""
    R0 = quat_to_mat(q0)
    hp, hR = handle_pose_mount
    hp_w = np.asarray(p0, float) + R0 @ np.asarray(hp, float)
    hR_w = R0 @ np.asarray(hR, float)
    j = {k: v for k, v in joint.items() if k not in ("axis_mount", "pivot_mount")}
    j["axis_world"] = [float(x) for x in R0 @ np.asarray(joint["axis_mount"], float)]
    if joint["type"] == "hinge":
        j["pivot_world"] = [float(x) for x in np.asarray(p0, float) + R0 @ np.asarray(joint["pivot_mount"], float)]
    c_b, h_b = mount_box_local
    const = {
        "entity": name, "kind": "fixture", "fixture": kind, "mass": float(handle_mass),
        "radius": float(handle["radius"]), "height": float(handle["length"]), "up_axis": [0, 0, 1],
        "handle": dict(handle), "joint": j,
        "handle_pose0": {"pos": [float(x) for x in hp_w], "quat": [float(x) for x in _mat_quat(hR_w)]},
        "mount": {"entity": mount_entity, "pos": [float(x) for x in p0], "quat": [float(x) for x in q0],
                  "front_normal_world": [float(x) for x in (R0 @ np.array([0.0, -1.0, 0.0]))],
                  "box_world": {"centre": [float(x) for x in (np.asarray(p0) + R0 @ np.asarray(c_b, float))],
                                "half": [float(x) for x in h_b], "quat": [float(x) for x in q0]}},
        "moving": {"entity": moving_entity, "mass": float(moving_mass)},
        "parts": [moving_entity, mount_entity, *extra_parts],
        "model": dict(model or {}), "refs": list(refs),
    }
    hook = FixtureHook(name, j["name"], dict(model or {}), k_real, ref_real)
    return const, hook


def hinge_q(p_handle, const) -> float:
    """Hinge angle of a fixture part from a measured handle position (thin wrapper of fixtures.joint_q_from_pose)."""
    from .fixtures import joint_q_from_pose
    return joint_q_from_pose(const, p_handle)


def FLOOR_PAIR(geom: str, mu: float, condim: int = 3) -> str:
    """An explicit contact pair between an object's foot geom and the floor with the object's own sliding friction
    (MuJoCo's default rule takes the max of the two geoms' friction, so the floor's 1.0 would win;
    contact_model's SUPPORT_FRICTION uses the same explicit object x support pairs). Not a grip pair: no body geom is involved."""
    return (f'<pair geom1="{geom}" geom2="floor" condim="{condim}" friction="{f(mu)} {f(mu)} 0.005 0.0001 0.0001"/>')
