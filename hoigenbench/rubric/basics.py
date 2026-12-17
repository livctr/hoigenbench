"""Task-agnostic basics: ramps, boolean runs, contact-episode cleaning, held-for-duration, stationarity, windows.

Conventions used by every rubric:
  * A frame index is an int; an undetected event is ``None`` and means "infinity" (CONTRACT §8, hmg_rubric §0).
  * A run of n frames lasts n / hz seconds; a gap of g frames lasts g / hz seconds.
  * Windows are inclusive frame ranges [lo, hi]; ``window(a, b, T)`` returns a Python slice or None if empty.
"""
from __future__ import annotations

import math

import numpy as np

EPS_T = 1e-9          # seconds; absorbs float error in n / hz comparisons

# hmg_rubric §0: "Contact episodes merge gaps under 30 ms and drop episodes shorter than 50 ms."
MERGE_GAP_S = 0.030
MIN_EPISODE_S = 0.050


# ---- scoring helpers ---------------------------------------------------------------------------------------------
def ramp(x, a: float, b: float):
    """ramp(x; a→b): 1 if x <= a, 0 if x >= b, linear in between. NaN -> 0. Works on scalars and arrays."""
    x = np.asarray(x, dtype=np.float64)
    if b == a:
        out = (x <= a).astype(np.float64)
    else:
        out = np.clip((b - x) / (b - a), 0.0, 1.0)
    out = np.where(np.isnan(x), 0.0, out)
    return float(out) if out.ndim == 0 else out


def frac(mask: np.ndarray) -> float:
    """Fraction of True in a boolean array (0 for an empty array)."""
    mask = np.asarray(mask, dtype=bool)
    return float(mask.mean()) if mask.size else 0.0


# ---- events as frames with None = infinity ----------------------------------------------------------------------
def ev_lt(a: int | None, b: int | None) -> bool:
    """a < b with None = infinity; a constraint that involves an undetected event fails (hmg_rubric M1)."""
    return a is not None and b is not None and a < b


def ev_le(a: int | None, b: int | None) -> bool:
    return a is not None and b is not None and a <= b


def window(a: int | None, b: int | None, T: int, a_open: bool = False, b_open: bool = False) -> slice | None:
    """Frames of [a, b] (or (a, b), [a, b) ...) as a slice. a undetected -> None (empty); b undetected -> to the end."""
    if a is None:
        return None
    lo = a + 1 if a_open else a
    hi = T - 1 if b is None else (b - 1 if b_open else b)
    hi = min(hi, T - 1)
    lo = max(lo, 0)
    if hi < lo:
        return None
    return slice(lo, hi + 1)


# ---- boolean runs ------------------------------------------------------------------------------------------------
def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(starts, ends) of the True runs of a 1-D boolean array; ends are exclusive."""
    m = np.asarray(mask, dtype=bool).astype(np.int8)
    if m.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]


def mask_from_runs(starts, ends, T: int) -> np.ndarray:
    out = np.zeros(T + 1, dtype=np.int32)
    np.add.at(out, np.asarray(starts, int), 1)
    np.add.at(out, np.asarray(ends, int), -1)
    return np.cumsum(out[:T]) > 0


def n_frames(seconds: float, hz: float) -> int:
    """Smallest frame count whose duration n / hz is >= seconds."""
    return max(1, int(math.ceil(seconds * hz - EPS_T * hz)))


def clean_episodes(mask: np.ndarray, hz: float, merge_gap_s: float = MERGE_GAP_S,
                   min_dur_s: float = MIN_EPISODE_S) -> np.ndarray:
    """Contact-episode cleaning: merge False gaps shorter than merge_gap_s between True runs, then drop True runs
    shorter than min_dur_s (hmg_rubric §0)."""
    mask = np.asarray(mask, dtype=bool)
    s, e = runs(mask)
    if len(s) == 0:
        return mask.copy()
    if len(s) > 1 and merge_gap_s > 0:
        gaps = (s[1:] - e[:-1]) / hz
        keep_break = gaps >= merge_gap_s - EPS_T
        s = np.concatenate([[s[0]], s[1:][keep_break]])
        e = np.concatenate([e[:-1][keep_break], [e[-1]]])
    if min_dur_s > 0:
        long = (e - s) / hz >= min_dur_s - EPS_T
        s, e = s[long], e[long]
    return mask_from_runs(s, e, len(mask))


def episodes(mask: np.ndarray, hz: float, clean: bool = True, **kw) -> list[tuple[int, int]]:
    """List of (start, end_exclusive) True runs, optionally after episode cleaning."""
    m = clean_episodes(mask, hz, **kw) if clean else np.asarray(mask, bool)
    s, e = runs(m)
    return [(int(a), int(b)) for a, b in zip(s, e)]


def held_for(mask: np.ndarray, hz: float, duration_s: float) -> np.ndarray:
    """(T,) bool: True at t iff mask holds on every frame of [t, t + n) with n / hz >= duration_s (forward-looking)."""
    mask = np.asarray(mask, dtype=bool)
    n = n_frames(duration_s, hz)
    out = np.zeros_like(mask)
    s, e = runs(mask)
    ok = (e - s) >= n
    for a, b in zip(s[ok], e[ok]):
        out[a:b - n + 1] = True
    return out


def first_true(mask: np.ndarray, start: int | None = 0, before: int | None = None) -> int | None:
    """First frame f >= start (and f < before, if given) where mask is True; None if none. start None -> None."""
    if start is None:
        return None
    mask = np.asarray(mask, dtype=bool)
    hi = len(mask) if before is None else min(before, len(mask))
    if start >= hi:
        return None
    idx = np.flatnonzero(mask[start:hi])
    return int(start + idx[0]) if idx.size else None


def first_held(mask: np.ndarray, hz: float, duration_s: float, start: int | None = 0,
               before: int | None = None) -> int | None:
    """First frame f >= start (f < before) from which mask holds for >= duration_s (the event frame = hold start)."""
    return first_true(held_for(mask, hz, duration_s), start, before)


def after(e: int | None) -> int | None:
    """Search start for an event defined 'after e' (strictly later frames); None if e is undetected."""
    return None if e is None else e + 1


# ---- kinematic basics -------------------------------------------------------------------------------------------
def lin_speed(pos: np.ndarray, hz: float) -> np.ndarray:
    """(T,) speed (m/s) from central differences of (T, 3) positions."""
    pos = np.asarray(pos, dtype=np.float64)
    if len(pos) < 2:
        return np.zeros(len(pos))
    return np.linalg.norm(np.gradient(pos, axis=0), axis=-1) * hz


def ang_speed(quat: np.ndarray, hz: float) -> np.ndarray:
    """(T,) angular speed (rad/s) from consecutive wxyz quaternions (central, averaged over both neighbours)."""
    q = np.asarray(quat, dtype=np.float64)
    if len(q) < 2:
        return np.zeros(len(q))
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    d = np.abs(np.sum(q[1:] * q[:-1], axis=-1)).clip(0, 1)
    step = 2 * np.arccos(d) * hz                       # (T-1,) rad/s between consecutive frames
    out = np.empty(len(q))
    out[0], out[-1] = step[0], step[-1]
    out[1:-1] = 0.5 * (step[1:] + step[:-1])
    return out


def stationary(pos: np.ndarray, quat: np.ndarray | None, hz: float, v_max: float = 0.01, w_max: float = 0.1,
               hold_s: float = 0.5) -> np.ndarray:
    """(T,) bool: linear speed < v_max (m/s) and angular speed < w_max (rad/s), held for >= hold_s from t
    (hmg_rubric §0 'stationary'; forward-looking so an event stamped stationary really is settled afterwards)."""
    still = lin_speed(pos, hz) < v_max
    if quat is not None:
        still &= ang_speed(quat, hz) < w_max
    return held_for(still, hz, hold_s)


def onset(speed: np.ndarray, hz: float, v_thresh: float, start: int = 0, before: int | None = None,
          sustain_s: float = 0.1) -> int | None:
    """First frame >= start where speed > v_thresh for >= sustain_s (sustain filters single-frame jitter)."""
    return first_held(np.asarray(speed) > v_thresh, hz, sustain_s, start, before)


def max_in(x: np.ndarray, sl: slice | None, default: float = np.nan) -> float:
    if sl is None:
        return default
    seg = np.asarray(x)[sl]
    return float(np.nanmax(seg)) if seg.size and not np.all(np.isnan(seg)) else default
