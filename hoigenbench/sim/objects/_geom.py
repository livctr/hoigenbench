"""Geometry helpers shared by the object builders: hollow axisymmetric walls made of rings of boxes, MJCF
number formatting, axisymmetric interior profiles (volume, fill height) and small rigid-transform utilities.

Profiles are lists of [z, r] (the interior's radius as a function of height, piecewise linear), the format of
constants["objects"][<name>]["interior_profile"] (CONTRACT.md section 4).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


def f(x: float) -> str:
    """Compact float formatting for MJCF attributes."""
    s = f"{float(x):.6g}"
    return "0" if s in ("-0", "0") else s


def fv(v: Iterable[float]) -> str:
    return " ".join(f(x) for x in v)


def attrs(**kw) -> str:
    out = []
    for k, v in kw.items():
        if v is None:
            continue
        if isinstance(v, (list, tuple, np.ndarray)):
            v = fv(v)
        elif isinstance(v, float):
            v = f(v)
        out.append(f'{k}="{v}"')
    return " ".join(out)


def ring_of_boxes(
    prefix: str,
    p0: Sequence[float],
    p1: Sequence[float],
    thickness: float,
    n: int,
    geom_attrs: str,
    phase: float = 0.0,
    extend: float = 0.0,
    start_index: int = 0,
) -> list[str]:
    """`n` boxes forming a polygonal frustum wall whose INNER surface runs from p0 = (r0, z0) to p1 = (r1, z1) in the
    body frame (axis = z), `thickness` thick (outwards). The boxes are wide enough to close the polygon at its outer
    surface, so there is no gap anywhere; each is lengthened by `extend` at both ends so that consecutive rings
    overlap at their corners. Returns <geom> strings named f"{prefix}_{i:02d}"."""
    r0, z0 = map(float, p0)
    r1, z1 = map(float, p1)
    dr, dz = r1 - r0, z1 - z0
    L = math.hypot(dr, dz)
    ur, uz = dr / L, dz / L                 # slant direction (in the r-z half plane)
    nr, nz = uz, -ur                        # outward normal (for dz > 0, points away from the axis)
    cr = 0.5 * (r0 + r1) + nr * thickness / 2
    cz = 0.5 * (z0 + z1) + nz * thickness / 2
    r_out_max = max(r0, r1) + abs(nr) * thickness + abs(ur) * extend
    hw = r_out_max * math.tan(math.pi / n) * 1.001
    out = []
    for i in range(n):
        th = phase + 2 * math.pi * i / n
        c, s = math.cos(th), math.sin(th)
        er = np.array([c, s, 0.0])
        et = np.array([-s, c, 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        pos = cr * er + cz * ez
        yax = ur * er + uz * ez             # local y = slant; local z = x cross y = outward normal
        size = (hw, L / 2 + extend, thickness / 2)
        out.append(
            f'<geom name="{prefix}_{start_index + i:02d}" type="box" size="{fv(size)}" pos="{fv(pos)}" '
            f'xyaxes="{fv(et)} {fv(yax)}" {geom_attrs}/>'
        )
    return out


def revolution_vertices(rings: Sequence[Sequence[float]], n: int, phase: float = 0.5, apothem: bool = True,
                        z0: float = 0.0) -> list[float]:
    """Vertices (flat x y z list, for a <mesh vertex=...>) of an n-sided solid of revolution through the given rings
    [(r, z), ...]: n vertices per ring at angles 2 pi (i + phase) / n, at radius r / cos(pi / n) when `apothem` (the
    facets' inscribed radius is r, as with ring_of_boxes) or r otherwise; z shifted by -z0. MuJoCo collides with a
    mesh's convex hull, so a convex profile gives one smooth (n-faceted) convex collider."""
    out: list[float] = []
    k = 1.0 / math.cos(math.pi / n) if apothem else 1.0
    for r, z in rings:
        for i in range(n):
            a = 2 * math.pi * (i + phase) / n
            out += [r * k * math.cos(a), r * k * math.sin(a), z - z0]
    return out


# ---- interior profiles ---------------------------------------------------------------------------------------------

def profile_volume(profile: Sequence[Sequence[float]], z_top: float | None = None) -> float:
    """Volume of the axisymmetric interior from its bottom up to z_top (default: the profile's top)."""
    prof = np.asarray(profile, dtype=float)
    z, r = prof[:, 0], prof[:, 1]
    if z_top is None:
        z_top = z[-1]
    V = 0.0
    for i in range(len(z) - 1):
        za, zb = z[i], min(z[i + 1], z_top)
        if zb <= za:
            break
        ra = r[i]
        rb = r[i] + (r[i + 1] - r[i]) * (zb - z[i]) / (z[i + 1] - z[i]) if z[i + 1] > z[i] else r[i + 1]
        V += math.pi * (zb - za) / 3 * (ra * ra + ra * rb + rb * rb)
    return V


def fill_height(volume: float, profile: Sequence[Sequence[float]]) -> float:
    """Height above the interior's bottom at which the interior holds `volume` (solves int_0^h A(z) dz = V); capped
    at the profile's top (an overfull container reports its full height)."""
    prof = np.asarray(profile, dtype=float)
    z0, z1 = prof[0, 0], prof[-1, 0]
    if volume <= 0:
        return 0.0
    if volume >= profile_volume(prof):
        return z1 - z0
    lo, hi = z0, z1
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if profile_volume(prof, mid) < volume:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) - z0


def profile_radius(profile: Sequence[Sequence[float]], z: np.ndarray) -> np.ndarray:
    prof = np.asarray(profile, dtype=float)
    return np.interp(z, prof[:, 0], prof[:, 1])


def inside_profile(p_local: np.ndarray, profile: Sequence[Sequence[float]]) -> np.ndarray:
    """(N,) bool: points (N, 3) in the container's frame inside its interior (z0 <= z <= z1 and rho <= r(z))."""
    prof = np.asarray(profile, dtype=float)
    z = p_local[:, 2]
    rho = np.hypot(p_local[:, 0], p_local[:, 1])
    return (z >= prof[0, 0]) & (z <= prof[-1, 0]) & (rho <= profile_radius(prof, z))


# ---- rigid transforms (wxyz quaternions) ---------------------------------------------------------------------------

def quat_to_mat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_mul(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_conj(q: Sequence[float]) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_z(angle: float) -> np.ndarray:
    return np.array([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])


def twist_angle_z(q: Sequence[float]) -> float:
    """Swing-twist decomposition about z: the twist angle (rad, in (-pi, pi]) of rotation q."""
    w, z = float(q[0]), float(q[3])
    if abs(w) < 1e-12 and abs(z) < 1e-12:
        return 0.0
    return 2.0 * math.atan2(z, w) if w >= 0 else 2.0 * math.atan2(-z, -w)


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
