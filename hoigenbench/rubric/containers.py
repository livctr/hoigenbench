"""Axisymmetric container interiors from constants' ``interior_profile`` [[z, r], ...] (object frame, z up):
inside(p) <=> z0 <= z <= z1 and rho <= r(z), r piecewise linear (CONTRACT §4). Fill height from a volume by solving
integral_{z0}^{z0+h} A(z) dz = V exactly (A = pi r^2, frustum segments), so tapered containers work.
"""
from __future__ import annotations

import numpy as np

from .signals import to_local


class Profile:
    def __init__(self, profile):
        p = np.asarray(profile, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2:
            raise ValueError("interior_profile must be [[z, r], ...] with >= 2 rows")
        p = p[np.argsort(p[:, 0], kind="stable")]
        self.z = p[:, 0]
        self.r = p[:, 1]
        self.z0, self.z1 = float(self.z[0]), float(self.z[-1])
        dz = np.diff(self.z)
        seg = np.pi * dz * (self.r[:-1] ** 2 + self.r[:-1] * self.r[1:] + self.r[1:] ** 2) / 3.0
        self.cumvol = np.concatenate([[0.0], np.cumsum(seg)])

    @property
    def height(self) -> float:
        return self.z1 - self.z0

    @property
    def volume(self) -> float:
        return float(self.cumvol[-1])

    def radius(self, z):
        return np.interp(z, self.z, self.r, left=np.nan, right=np.nan)

    def inside_local(self, p_local, margin: float = 0.0) -> np.ndarray:
        """p_local (..., 3) in the container frame -> bool. margin > 0 grows the interior (radially and in z)."""
        p = np.asarray(p_local, dtype=np.float64)
        z = p[..., 2]
        rho = np.hypot(p[..., 0], p[..., 1])
        zc = np.clip(z, self.z0, self.z1)
        r = np.interp(zc, self.z, self.r)
        return (z >= self.z0 - margin) & (z <= self.z1 + margin) & (rho <= r + margin)

    def inside(self, points_world, pos, quat, margin: float = 0.0, chunk: int = 1024) -> np.ndarray:
        """points (T, N, 3) world, container pose (T, 3)/(T, 4) -> (T, N) bool (processed in frame chunks)."""
        points_world = np.asarray(points_world)
        T = points_world.shape[0]
        out = np.zeros(points_world.shape[:-1], dtype=bool)
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            out[a:b] = self.inside_local(to_local(points_world[a:b], pos[a:b], quat[a:b]), margin)
        return out

    def volume_to(self, h):
        """Interior volume below height h above z0 (h clipped to the profile)."""
        h = np.clip(np.asarray(h, dtype=np.float64), 0.0, self.height)
        z = self.z0 + h
        i = np.clip(np.searchsorted(self.z, z, side="right") - 1, 0, len(self.z) - 2)
        ra = self.r[i]
        s = z - self.z[i]
        k = (self.r[i + 1] - ra) / np.maximum(self.z[i + 1] - self.z[i], 1e-12)
        rb = ra + k * s
        part = np.pi * s * (ra ** 2 + ra * rb + rb ** 2) / 3.0
        return self.cumvol[i] + part

    def height_for_volume(self, V):
        """Solve integral_0^h A = V for h (m above z0); V beyond the container volume -> full height."""
        V = np.asarray(V, dtype=np.float64)
        Vc = np.clip(V, 0.0, self.volume)
        i = np.clip(np.searchsorted(self.cumvol, Vc, side="right") - 1, 0, len(self.z) - 2)
        ra = self.r[i]
        L = self.z[i + 1] - self.z[i]
        k = (self.r[i + 1] - ra) / np.maximum(L, 1e-12)
        dV = Vc - self.cumvol[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            # V(s) = pi/(3k) * ((ra + k s)^3 - ra^3)  ->  s = ((3 k dV / pi + ra^3)^(1/3) - ra) / k
            s_taper = (np.cbrt(3.0 * k * dV / np.pi + ra ** 3) - ra) / k
            s_cyl = dV / (np.pi * ra ** 2)
        s = np.where(np.abs(k) < 1e-9, s_cyl, s_taper)
        s = np.clip(np.nan_to_num(s), 0.0, L)
        h = self.z[i] + s - self.z0
        out = np.where(V >= self.volume, self.height, h)
        return float(out) if out.ndim == 0 else out

    def fill_fraction(self, V, inner_height: float | None = None):
        """Water height / inner height (default: the profile's height)."""
        H = self.height if inner_height is None else inner_height
        return self.height_for_volume(V) / H
