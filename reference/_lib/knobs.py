"""knobs: one documented way for a plan to read tunable parameters from outside (tools/search.py).

STATUS: opt-in, new; no reference plan imports it. Plans that already read their own env vars (lamp_bulb `LB_FT`) or
a JSON env var (sharpen_pencil `SN`) need no change: tools/search.py sets those directly (knob spec `env:` /
`json_env:` + `key:`). New or stageplan plans read knobs here:

    from _lib.knobs import knob
    F_THUMB = knob("F_thumb", 4.0)                    # float (type of the default), else the default
    AZ = knob("A.az", 300)                            # int; stage choices: Stage(..., choices={"az": AZ})
    MODE = knob("mode", "rim", choices=("rim", "pad"))

Sources, first hit wins: $HGB_KNOBS (inline JSON object, or "@<path>" to a JSON file), then the env var named like
the knob (dots -> "_", upper case: "A.az" -> A_AZ), then the default. The value is cast to the default's type (bool
accepts 1/0/true/false). Every knob read is remembered: used() -> {name: value} (a plan may mark it into its log).

Exact resume (hoigenbench/exact_resume.py): a knob read at plan build time is fine as long as no ACTION before the checkpoint
changes; tools/search.py checks every trial's resume.replay_exact and flags / re-runs the ones that are not.
"""
from __future__ import annotations

import json
import os

_CACHE: dict | None = None
_USED: dict = {}


def _overrides() -> dict:
    global _CACHE
    raw = os.environ.get("HGB_KNOBS", "")
    key = raw
    if _CACHE is not None and _CACHE.get("_raw") == key:
        return _CACHE["d"]
    d = {}
    if raw:
        txt = open(raw[1:]).read() if raw.startswith("@") else raw
        d = json.loads(txt)
        if not isinstance(d, dict):
            raise ValueError(f"HGB_KNOBS must be a JSON object, got {type(d).__name__}")
    _CACHE = {"_raw": key, "d": d}
    return d


def _cast(v, default):
    if default is None:
        return v
    if isinstance(default, bool):
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "yes", "on")
        return bool(v)
    if isinstance(default, int):
        return int(round(float(v)))
    if isinstance(default, float):
        return float(v)
    if isinstance(default, (list, tuple, dict)) and isinstance(v, str):
        return json.loads(v)
    return type(default)(v) if not isinstance(v, type(default)) else v


def env_name(name: str) -> str:
    return name.replace(".", "_").replace("-", "_").upper()


def knob(name: str, default=None, choices=None):
    """The knob's value: $HGB_KNOBS[name], else env var env_name(name), else `default` (cast to the default's type)."""
    d = _overrides()
    if name in d:
        v = d[name]
    else:
        e = os.environ.get(env_name(name))
        v = default if e is None else e
    v = _cast(v, default)
    if choices is not None and v not in choices:
        raise ValueError(f"knob {name}={v!r} is not one of {tuple(choices)}")
    _USED[name] = v
    return v


def used() -> dict:
    return dict(_USED)
