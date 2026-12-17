"""Object-intrinsic grasp descriptors: a human grasp on a dataset object -> numbers that transfer to a catalog primitive.

    from hoigenbench.grasp.priors.geometry import round_wrap_descriptor, plan_wrap_seeds, contact_targets
    d = round_wrap_descriptor(kp21, base, axis, height)       # a side wrap of an upright round body (right hand)
    seeds = plan_wrap_seeds([d1, d2, ...], height=obj_h)     # medians / IQR -> power / plan_wrap keyword seeds
    pts = contact_targets(d, radius, height)                  # palm / thumb tip / index tip targets on OUR cylinder

Why descriptors and not poses: a person's hand and the dataset's object differ in size from this body's hand and the
catalog object, so a wrist pose copied in metres lands the palm in the wrong place. Normalised, object-relative
numbers (height as a fraction of the body, azimuths measured from the palm contact, the knuckle line's tilt from the
axis) are what plan_wrap / the power family take (validation.grasp_wrap.plan_wrap: h_palm, tilt_deg, thumb_az_deg,
thumb_z), so they transfer by construction. Conventions follow plan_wrap: right hand (mirror a left one first:
keypoints.mirror_x and the object frame), azimuths in deg counter-clockwise seen from +axis, + = the fingers' way
round, the palm contact = the midpoint of the index and little MCPs (plan_wrap's palm site under the MCP line,
grasp_wrap.HandKin.PALM_FRAC = 1), tilt + = index end up. No dataset values in this file.
"""
from __future__ import annotations

import math

import numpy as np


def _frame(axis):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - (ref @ a) * a
    e1 /= np.linalg.norm(e1)
    return np.c_[e1, np.cross(a, e1), a]


def _wrap_deg(a: float) -> float:
    return math.degrees((a + math.pi) % (2 * math.pi) - math.pi)


def round_wrap_descriptor(kp21: np.ndarray, base, axis, height: float, radius: float | None = None) -> dict:
    """Descriptor of a RIGHT-hand grasp on an upright round body (base point on the axis at the support, unit axis,
    body height; all in the keypoints' frame, metres). Keys: h_palm_m, h_frac, palm_dist_axis_m, tilt_deg,
    thumb_az_deg, thumb_dz_m (thumb tip height above the palm contact), index_tip_az_deg, side_wrap (bool: the palm
    beside the body, below its top, the knuckle line within -45..60 deg of the axis)."""
    F = _frame(axis)
    L = (np.asarray(kp21, float) - np.asarray(base, float)) @ F          # object frame: z = axis, base at 0
    mcp = 0.5 * (L[5] + L[17])
    az_p = math.atan2(mcp[1], mcp[0])
    n_out = np.array([math.cos(az_p), math.sin(az_p), 0.0])
    tang = np.cross([0.0, 0.0, 1.0], n_out)
    k = L[5] - L[17]
    tilt = math.degrees(math.atan2(-(k @ tang), k[2]))
    d = {"h_palm_m": float(mcp[2]), "h_frac": float(mcp[2] / height), "palm_dist_axis_m": float(np.hypot(*mcp[:2])),
         "tilt_deg": tilt, "thumb_az_deg": _wrap_deg(math.atan2(L[4][1], L[4][0]) - az_p),
         "thumb_dz_m": float(L[4][2] - mcp[2]), "index_tip_az_deg": _wrap_deg(math.atan2(L[8][1], L[8][0]) - az_p)}
    r = radius if radius is not None else d["palm_dist_axis_m"] - 0.03
    d["side_wrap"] = bool(0.05 < d["h_frac"] < 0.95 and -45.0 < tilt < 60.0 and d["palm_dist_axis_m"] < r + 0.05)
    return d


def plan_wrap_seeds(descs: list[dict], height: float | None = None, q: tuple = (25, 75)) -> dict:
    """Seeds for power / plan_wrap from the side wraps among `descs`: median tilt and thumb azimuth, the inter-quartile
    thumb height window relative to the palm, and (if height is given) the palm height h = median h_frac x height.
    Returns {} if there is no side wrap."""
    S = [d for d in descs if d.get("side_wrap")]
    if not S:
        return {}
    v = lambda k: np.array([d[k] for d in S], float)
    out = {"n": len(S), "tilt_deg": float(np.median(v("tilt_deg"))), "thumb_az_deg": float(np.median(v("thumb_az_deg"))),
           "thumb_dz_m": [float(np.percentile(v("thumb_dz_m"), q[0])), float(np.percentile(v("thumb_dz_m"), q[1]))],
           "h_frac": float(np.median(v("h_frac")))}
    if height is not None:
        out["h_m"] = out["h_frac"] * float(height)
    return out


def contact_targets(desc: dict, radius: float, height: float, palm_az_deg: float = 0.0) -> dict:
    """The descriptor's contacts placed on THIS catalog cylinder (object frame: base at the origin, +z the axis):
    {name: (point (3,), outward normal (3,))} for the palm contact, the thumb tip and the index tip, at the same
    normalised palm height and the same azimuths from the palm (the palm at palm_az_deg). Thumb / index heights keep
    their offset from the palm in metres (fingers do not scale with the object)."""
    h = float(np.clip(desc["h_frac"] * height, 0.0, height))
    out = {}
    for name, az, z in (("palm", 0.0, h), ("thumb_tip", desc["thumb_az_deg"], h + desc["thumb_dz_m"]),
                        ("index_tip", desc["index_tip_az_deg"], h)):
        a = math.radians(palm_az_deg + az)
        n = np.array([math.cos(a), math.sin(a), 0.0])
        out[name] = (n * radius + np.array([0.0, 0.0, float(np.clip(z, 0.0, height))]), n)
    return out
