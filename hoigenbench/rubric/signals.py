"""Kinematic signals, vectorised over frames: quaternion algebra (wxyz), swing-twist, unwrapped relative yaw, tilt,
forearm twist, path length / straightness, frame transforms.

All quaternions are wxyz (MuJoCo). Functions accept (..., 4) arrays and broadcast.
"""
from __future__ import annotations

import numpy as np

Z = np.array([0.0, 0.0, 1.0])


# ---- quaternion algebra -----------------------------------------------------------------------------------------
def qnorm(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qconj(q):
    q = np.asarray(q, dtype=np.float64)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def qmul(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def qrot(q, v):
    """Rotate vectors v (..., 3) by unit quaternions q (..., 4)."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def qinvrot(q, v):
    """Rotate world vectors into the frame q (R^T v)."""
    return qrot(qconj(q), v)


def qaxis(axis, angle):
    """Quaternion(s) for a rotation of `angle` (rad) about unit `axis`."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = np.asarray(angle, dtype=np.float64)
    shape = np.broadcast_shapes(axis.shape[:-1], angle.shape)
    axis = np.broadcast_to(axis, shape + (3,))
    angle = np.broadcast_to(angle, shape)[..., None]
    return np.concatenate([np.cos(angle / 2), np.sin(angle / 2) * axis], axis=-1)


def qangle(q):
    """Rotation angle in [0, pi] of unit quaternion(s)."""
    q = qnorm(q)
    return 2.0 * np.arctan2(np.linalg.norm(q[..., 1:], axis=-1), np.abs(q[..., 0]))


def qdist(q1, q2):
    """Angle (rad) of the rotation taking orientation q1 to q2."""
    return qangle(qmul(qconj(q1), q2))


def qmat(q):
    """(..., 3, 3) rotation matrices."""
    q = qnorm(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat2q(R):
    """Rotation matrix (3, 3) -> wxyz quaternion (single matrix; used by fixtures)."""
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def qslerp(q0, q1, s):
    """Spherical interpolation between two unit quaternions for s in [0, 1] (array)."""
    q0 = qnorm(q0)
    q1 = qnorm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    s = np.asarray(s, dtype=np.float64)[..., None]
    if d > 0.9995:
        return qnorm(q0 + s * (q1 - q0))
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


# ---- swing-twist ------------------------------------------------------------------------------------------------
def swing_twist(q, axis):
    """Decompose q = swing * twist, twist about `axis` (unit, expressed in the frame q right-multiplies, i.e. the
    child/local frame). Returns (swing, twist, twist_angle in (-pi, pi])."""
    q = qnorm(q)
    d = np.asarray(axis, dtype=np.float64)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    proj = np.sum(q[..., 1:] * d, axis=-1)
    angle = 2.0 * np.arctan2(proj, q[..., 0])
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    twist = qaxis(np.broadcast_to(d, q[..., 1:].shape), angle)
    swing = qmul(q, qconj(twist))
    return swing, twist, angle


def twist_angle(q, axis):
    """Twist angle (rad, wrapped to (-pi, pi]) of q about axis (child frame)."""
    return swing_twist(q, axis)[2]


def relative_yaw(q_ref, q_obj, axis=Z):
    """phi(t): yaw of q_obj relative to q_ref about the ref's local `axis`, unwrapped over frames (rad).
    Positive = counter-clockwise viewed from the tip of the axis (right-hand rule)."""
    q_rel = qmul(qconj(q_ref), q_obj)
    return np.unwrap(twist_angle(q_rel, axis))


def forearm_twist(q_upper, q_hand, p_elbow, p_wrist):
    """psi(t): twist of the hand relative to the upper arm about the forearm axis (elbow -> wrist), unwrapped (rad).
    Skeleton-agnostic: pronation spread over elbow and wrist joints is captured as long as the upper-arm and hand
    frames are logged. The forearm axis is re-measured every frame and expressed in the hand frame."""
    u = np.asarray(p_wrist, np.float64) - np.asarray(p_elbow, np.float64)
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    d_hand = qinvrot(q_hand, u)
    q_rel = qmul(qconj(q_upper), q_hand)
    return np.unwrap(twist_angle(q_rel, d_hand))


def tilt(q, up_local=Z):
    """Angle (rad) between the object's up axis (local +z by default) and world z."""
    up = qrot(q, np.broadcast_to(np.asarray(up_local, np.float64), np.shape(q)[:-1] + (3,)))
    return np.arccos(np.clip(up[..., 2] / np.linalg.norm(up, axis=-1), -1.0, 1.0))


def axis_angle_between(q1, q2, axis=Z):
    """Angle (rad) between the local `axis` of two orientations (e.g. cap vs bottle axis)."""
    a = qrot(q1, np.broadcast_to(axis, np.shape(q1)[:-1] + (3,)))
    b = qrot(q2, np.broadcast_to(axis, np.shape(q2)[:-1] + (3,)))
    return np.arccos(np.clip(np.sum(a * b, -1), -1.0, 1.0))


def line_axis_angle(v, axis):
    """Unsigned angle (rad, [0, pi/2]) between line direction(s) v and axis direction(s)."""
    v = np.asarray(v, np.float64)
    axis = np.asarray(axis, np.float64)
    c = np.abs(np.sum(v * axis, -1)) / (np.linalg.norm(v, axis=-1) * np.linalg.norm(axis, axis=-1) + 1e-12)
    return np.arccos(np.clip(c, 0.0, 1.0))


# ---- frames -----------------------------------------------------------------------------------------------------
def to_local(points, pos, quat):
    """World points -> frame (pos, quat). points (T, ..., 3) with pos (T, 3), quat (T, 4) broadcasting over the
    middle dims."""
    points = np.asarray(points, np.float64)
    pos = np.asarray(pos, np.float64)
    quat = np.asarray(quat, np.float64)
    extra = points.ndim - pos.ndim
    pos = pos.reshape(pos.shape[:1] + (1,) * extra + (3,))
    quat = quat.reshape(quat.shape[:1] + (1,) * extra + (4,))
    return qinvrot(quat, points - pos)


def to_world(points_local, pos, quat):
    points_local = np.asarray(points_local, np.float64)
    pos = np.asarray(pos, np.float64)
    quat = np.asarray(quat, np.float64)
    extra = points_local.ndim - pos.ndim
    pos = pos.reshape(pos.shape[:1] + (1,) * extra + (3,))
    quat = quat.reshape(quat.shape[:1] + (1,) * extra + (4,))
    return qrot(quat, points_local) + pos


def relative_pose(pos_ref, quat_ref, pos, quat):
    """Pose of (pos, quat) in the frame (pos_ref, quat_ref), per frame."""
    p = qinvrot(quat_ref, np.asarray(pos, np.float64) - np.asarray(pos_ref, np.float64))
    q = qmul(qconj(quat_ref), quat)
    return p, q


def pose_drift(pos, quat, ref: int):
    """Max position drift (m) and max rotation (rad) of a pose track relative to its value at frame index `ref`."""
    dp = np.linalg.norm(pos - pos[ref], axis=-1)
    dq = qdist(np.broadcast_to(quat[ref], quat.shape), quat)
    return float(dp.max()), float(dq.max())


# ---- paths ------------------------------------------------------------------------------------------------------
def path_length(p) -> float:
    p = np.asarray(p, np.float64)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum()) if len(p) > 1 else 0.0


def straightness(p, min_dist: float = 1e-3) -> float:
    """rho = path length / straight-line distance between the endpoints (>= 1; inf if the endpoints coincide)."""
    p = np.asarray(p, np.float64)
    if len(p) < 2:
        return float("inf")
    d = float(np.linalg.norm(p[-1] - p[0]))
    return path_length(p) / d if d > min_dist else float("inf")


# ---- 2-D polygon ------------------------------------------------------------------------------------------------
def point_in_polygon(xy, poly) -> np.ndarray:
    """Even-odd rule. xy (..., 2), poly (M, 2)."""
    xy = np.asarray(xy, np.float64)
    poly = np.asarray(poly, np.float64)
    x, y = xy[..., 0], xy[..., 1]
    inside = np.zeros(x.shape, dtype=bool)
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (x < xc)
    return inside


def polygon_edge_distance(xy, poly) -> np.ndarray:
    """Distance from points to the polygon boundary (unsigned)."""
    xy = np.asarray(xy, np.float64)
    poly = np.asarray(poly, np.float64)
    best = np.full(xy.shape[:-1], np.inf)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        ab = b - a
        t = np.clip(np.sum((xy - a) * ab, -1) / max(float(ab @ ab), 1e-12), 0, 1)
        d = np.linalg.norm(xy - (a + t[..., None] * ab), axis=-1)
        best = np.minimum(best, d)
    return best


def inset_inside(xy, poly, margin: float) -> np.ndarray:
    """Inside the polygon and at least `margin` from its edge."""
    return point_in_polygon(xy, poly) & (polygon_edge_distance(xy, poly) >= margin)
