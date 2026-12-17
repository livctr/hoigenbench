"""Grasp predicates on logged contacts (hmg_rubric §0): cyl(H, O) (cylindrical / power grasp) and tripod(H, O)
(thumb-index-middle fingertip pinch). Contact azimuths around an object's axis come from the logged contact points.

`ctx` is anything with ``.ct`` (ContactTable), ``.log`` (Log) and ``.memo(key, fn)`` (the engine's Context).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .anatomy import LONG_FINGERS, HandMap
from .contacts import ffill_points
from .signals import Z, line_axis_angle, qrot, to_local


@dataclass
class Predicate:
    """A per-frame predicate with its named component masks (for notes / evidence)."""
    name: str
    holds: np.ndarray
    parts: dict[str, np.ndarray] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)

    def failing(self, sl: slice | int | None = None) -> dict[str, float]:
        """Fraction of frames in sl on which each component fails."""
        out = {}
        for k, m in self.parts.items():
            seg = m[sl] if sl is not None else m
            seg = np.atleast_1d(seg)
            out[k] = float((~seg).mean()) if seg.size else 0.0
        return out

    def why(self, f: int) -> str:
        bad = [self.labels.get(k, k) for k, m in self.parts.items() if not m[f]]
        return "; ".join(bad) if bad else "holds"

    def worst(self, sl: slice | None) -> str:
        fails = self.failing(sl)
        if not fails:
            return ""
        k = max(fails, key=fails.get)
        return f"{self.labels.get(k, k)} ({fails[k]:.0%} of frames)" if fails[k] > 0 else ""


def link_contacts_local(ctx, links: list[str], obj: str) -> tuple[np.ndarray, np.ndarray]:
    """(T, L) cleaned contact masks of each link with obj, and (T, L, 3) contact points in obj's frame (NaN where
    the link does not touch; merged gaps carry the last point forward)."""
    def build():
        ct = ctx.ct
        pos, quat = ctx.log.obj_pose(obj)
        masks = ct.c_each(links, obj)
        pts = np.stack([ffill_points(ct.point(l, obj), masks[:, j]) for j, l in enumerate(links)], axis=1)
        local = to_local(pts, pos, quat)
        return masks, local
    return ctx.memo(("link_contacts_local", tuple(links), obj), build)


def max_azimuth_gap(az: np.ndarray) -> np.ndarray:
    """(T,) largest circular gap (rad) between the valid azimuths of each row of az (T, L) (NaN = absent).
    Rows with fewer than 2 azimuths get 2*pi (no wrap)."""
    az = np.asarray(az, dtype=np.float64)
    T, L = az.shape
    if L == 0:
        return np.full(T, 2 * np.pi)
    a = np.mod(az, 2 * np.pi)
    a = np.where(np.isnan(a), np.inf, a)
    a = np.sort(a, axis=1)
    n = np.sum(np.isfinite(a), axis=1)
    with np.errstate(invalid="ignore"):
        d = np.diff(a, axis=1)                                # (T, L-1); inf/NaN where either end is absent
        d = np.where(np.isfinite(d), d, -np.inf)
        inner = d.max(axis=1) if L > 1 else np.full(T, -np.inf)
        last = a[np.arange(T), np.maximum(n - 1, 0)]
        wrap = a[:, 0] + 2 * np.pi - last
        gap = np.maximum(inner, wrap)
    return np.where(n >= 2, gap, 2 * np.pi)


def cyl(ctx, hand: HandMap, obj: str, *, below_z: float | None = None, forbid: tuple[str, ...] = (),
        min_fingers: int = 3, max_gap: float = np.pi, knuckle_max: float = np.pi / 4) -> Predicate:
    """cyl(H, O): (1) palm touches O; (2) >= 3 of {index, middle, ring, little} touch O with a phalanx; (3) the thumb
    touches O; (4) contact azimuths around O's axis leave no gap > 180 deg; (5) the knuckle line (index MCP -> little
    MCP) is within 45 deg of O's axis; (6, optional) every hand contact with O is below `below_z` (O's frame) and the
    hand touches none of `forbid` (e.g. the bottle's shoulder and its cap)."""
    key = ("cyl", hand.side, obj, below_z, tuple(forbid), min_fingers, max_gap, knuckle_max)

    def build():
        log, ct = ctx.log, ctx.ct
        links = hand.links
        masks, local = link_contacts_local(ctx, links, obj)
        col = {l: j for j, l in enumerate(links)}
        palm = masks[:, col[hand.palm]]
        nf = np.zeros(log.T, dtype=np.int64)
        for f in LONG_FINGERS:
            nf += masks[:, [col[l] for l in hand.fingers[f]]].any(axis=1)
        fingers = nf >= min_fingers
        thumb = masks[:, [col[l] for l in hand.fingers["thumb"]]].any(axis=1)
        az = np.where(masks, np.arctan2(local[..., 1], local[..., 0]), np.nan)
        gap = max_azimuth_gap(az)
        wrap = gap <= max_gap + 1e-9
        _, q_obj = log.obj_pose(obj)
        axis = qrot(q_obj, np.broadcast_to(Z, (log.T, 3)))
        kn = log.link_pose(hand.mcp_little)[0] - log.link_pose(hand.mcp_index)[0]
        kang = line_axis_angle(kn, axis)
        knuckle = kang <= knuckle_max
        parts = {"palm": palm, "fingers": fingers, "thumb": thumb, "wrap": wrap, "knuckles": knuckle}
        labels = {"palm": "palm not touching", "fingers": f"fewer than {min_fingers} fingers touching",
                  "thumb": "thumb not touching", "wrap": f"contacts leave an azimuth gap > {np.degrees(max_gap):.0f} deg",
                  "knuckles": "knuckle line > 45 deg from the object axis"}
        if below_z is not None or forbid:
            ok = np.ones(log.T, dtype=bool)
            if below_z is not None:
                z = np.where(masks, local[..., 2], -np.inf)
                ok &= ~(z >= below_z).any(axis=1)
            if forbid:
                ok &= ~ct.c(links, list(forbid))
            parts["placement"] = ok
            labels["placement"] = "a contact is above the shoulder / on " + "/".join(forbid)
        holds = np.logical_and.reduce(list(parts.values()))
        pred = Predicate(f"cyl({hand.side}, {obj})", holds, parts, labels)
        pred.gap = gap
        pred.n_fingers = nf
        pred.knuckle_angle = kang
        return pred

    return ctx.memo(key, build)


def tripod(ctx, hand: HandMap, obj: str, *, radius: float, min_radius_frac: float = 0.8,
           max_gap: float = np.pi, fingers: tuple[str, str, str] = ("thumb", "index", "middle")) -> Predicate:
    """tripod(H, O): (1) the distal links of thumb, index and middle all touch O; (2) the palm, ring, little and all
    non-distal phalanges do not; (3) each fingertip contact is at radius >= 0.8 * radius (edge / side wall, not the
    top face); (4) the three contact azimuths leave no gap > 180 deg."""
    key = ("tripod", hand.side, obj, radius, min_radius_frac, max_gap, fingers)

    def build():
        ct = ctx.ct
        tips = [hand.distal(f) for f in fingers]
        masks, local = link_contacts_local(ctx, tips, obj)
        all_tips = masks.all(axis=1)
        others = [hand.palm] + [l for f in hand.fingers for l in hand.fingers[f]
                                if l not in tips]
        clean = ~ct.c(others, obj)
        rho = np.hypot(local[..., 0], local[..., 1])
        edge = np.where(masks, rho >= min_radius_frac * radius - 1e-9, False).all(axis=1)
        az = np.where(masks, np.arctan2(local[..., 1], local[..., 0]), np.nan)
        gap = max_azimuth_gap(az)
        surround = gap <= max_gap + 1e-9
        parts = {"tips": all_tips, "only_tips": clean, "edge": edge, "surround": surround}
        labels = {"tips": "not all three fingertips touch", "only_tips": "palm / other phalanges touch",
                  "edge": f"a fingertip contact is inside {min_radius_frac:g} R (top face)",
                  "surround": "fingertips leave an azimuth gap > 180 deg"}
        holds = np.logical_and.reduce(list(parts.values()))
        pred = Predicate(f"tripod({hand.side}, {obj})", holds, parts, labels)
        pred.gap = gap
        pred.rho = rho
        return pred

    return ctx.memo(key, build)
