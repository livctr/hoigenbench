"""Pilot family: the power family's planner seeded by a human grasp prior. Code only; the prior's numbers
live in a LOCAL file (they are derived from non-commercial datasets and stay out of the repository).

    hgb grasptest --object soda_can_12oz --family hoigenbench.grasp.priors.power_prior --seeds 101-110 \\
        --tune prior_file='"/path/to/prior.json"'          # or the environment variable HGB_GRASP_PRIOR

What the prior seeds (prior file key "round_wrap", built by the retargeting pipeline of this package from human side
wraps of round bodies):
* tilt_deg       -> power TUNE tilt_deg (the knuckle line's tilt from the object axis; power default 15 short / 20 tall)
* thumb_az_deg   -> the wrap shape's thumb pad azimuth from the palm contact (power / hand.py default -145)
* thumb_dz_m     -> the thumb pad window relative to the palm contact height h: shape thumb_z = (h + lo, h + hi), capped
                    12 mm under the body's top (hand.py default: short (h - 5, h + 25 mm), tall (h + 5, h + 65 mm))
Everything else is power.py unchanged (same geometry, approach, closure, hold, release): the comparison isolates the
seeds. power.py is imported, never edited; the thumb azimuth reaches HandModel.shape through a per-trial wrapper of
ctx.hands[side].shape because power.TUNE has no thumb_az key (opt-in requested from W in the status file).
A missing prior file makes the family decline (NotImplementedError: the bench records n/a, not a failure).
"""
from __future__ import annotations

import json
import os

from hoigenbench.grasp.families import power as _P

FAMILY = "power_prior"
VERSION = "0.1"
GRASP_TYPES = list(_P.GRASP_TYPES)
TUNED_ON: list[str] = []            # the seeds come from human data, not from bench seeds
TUNE = {**_P.TUNE, "prior_file": None, "prior_key": "round_wrap", "use_tilt": True, "use_thumb_az": True,
        "use_thumb_z": True}


def applicable(obj: dict, intent: str) -> float:
    return _P.applicable(obj, intent)


def load_prior(path: str | None = None, key: str = "round_wrap") -> dict:
    p = path or os.environ.get("HGB_GRASP_PRIOR")
    if not p or not os.path.exists(p):
        raise NotImplementedError("power_prior: no prior file (tune prior_file or HGB_GRASP_PRIOR)")
    with open(p) as fh:
        return json.load(fh)[key]


def grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict | None = None):
    T = {**TUNE, **(tune or {})}
    pr = load_prior(T["prior_file"], T["prior_key"])
    ptune = {k: v for k, v in T.items() if k in _P.TUNE}
    seeds = {}
    if T["use_tilt"] and pr.get("tilt_deg") is not None:
        ptune["tilt_deg"] = float(pr["tilt_deg"])
        seeds["tilt_deg"] = ptune["tilt_deg"]
    if T["use_thumb_z"] and pr.get("thumb_dz_m") is not None:
        g = _P._plan_geometry(obj or {}, name, ctx, {**_P.TUNE, **ptune})
        lo, hi = (float(x) for x in pr["thumb_dz_m"])
        top = float(g["height"]) - 0.012
        z = (round(g["h"] + lo, 4), round(min(g["h"] + hi, top), 4))
        if z[1] > z[0]:
            ptune["shape_kw"] = {**dict(ptune.get("shape_kw") or {}), "thumb_z": z}
            seeds["thumb_z"] = z
    if T["use_thumb_az"] and pr.get("thumb_az_deg") is not None:
        hm = ctx.hands[side]
        az = float(pr["thumb_az_deg"])
        if getattr(hm, "_g2_prior_az", None) != az:
            orig = getattr(hm, "_g2_orig_shape", None) or hm.shape
            hm._g2_orig_shape = orig

            def shape(kind, radius, _orig=orig, _az=az, **kw):
                if kind == "wrap":
                    kw["thumb_az"] = _az
                return _orig(kind, radius, **kw)
            hm.shape = shape
            hm._g2_prior_az = az
        seeds["thumb_az_deg"] = az
    gs = _P.grasp_steps(obj, name, side, ctx, ptune)
    gs.meta = {**dict(gs.meta or {}), "prior": {"key": T["prior_key"], "seeds": seeds,
                                                "source": pr.get("source"), "n": pr.get("n")}}
    return gs
