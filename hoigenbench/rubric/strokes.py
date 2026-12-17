"""Turn strokes (hmg_rubric §0), reusable for any knob / lid / cap / screw:

* grip episode: an interval in which >= 2 of the hand's {thumb, index, middle} distal links touch the object
  (contact episodes, cleaned);
* productive stroke: a grip episode with delta-phi >= +min_angle (direction +1) or <= -min_angle (direction -1);
* valid release: a gap between consecutive productive strokes containing >= 50 ms without any hand-object contact,
  during which the object counter-rotates <= 10 deg.

phi is supplied as per-frame increments ``dphi`` (dphi[t] = phi[t] - phi[t-1], dphi[0] = 0), so a rubric can count
rotation only while it is meaningful (e.g. while a cap is on its bottle).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .anatomy import HandMap
from .basics import EPS_T, clean_episodes, runs


@dataclass
class Stroke:
    start: int                 # first frame (inclusive)
    end: int                   # last frame (inclusive)
    dphi: float                # rad, object rotation over the stroke (signed)
    productive: bool = False
    dpsi: float = float("nan")  # rad, forearm twist over the stroke (filled by callers that need it)

    def as_dict(self, t: np.ndarray) -> dict:
        return {"t0": float(t[self.start]), "t1": float(t[self.end]), "dphi_deg": float(np.degrees(self.dphi)),
                "dpsi_deg": float(np.degrees(self.dpsi))}


@dataclass
class Gap:
    start: int                 # first frame after stroke k
    end: int                   # last frame before stroke k+1
    release_s: float           # longest run without hand-object contact (s)
    counter: float             # max counter-rotation (rad, >= 0)
    valid: bool
    dpsi: float = float("nan")

    def as_dict(self, t: np.ndarray) -> dict:
        return {"t0": float(t[self.start]), "t1": float(t[self.end]), "release_s": self.release_s,
                "counter_deg": float(np.degrees(self.counter)), "valid": self.valid,
                "dpsi_deg": float(np.degrees(self.dpsi))}


def grip_mask(ctx, hand: HandMap, obj: str, fingers=("thumb", "index", "middle"), min_count: int = 2) -> np.ndarray:
    """(T,) cleaned: >= min_count of the fingers' distal links touch obj."""
    def build():
        m = ctx.ct.c_each([hand.distal(f) for f in fingers], obj)
        return clean_episodes(m.sum(axis=1) >= min_count, ctx.hz)
    return ctx.memo(("grip_mask", hand.side, obj, tuple(fingers), min_count), build)


def episodes_in(mask: np.ndarray, sl: slice | None) -> list[tuple[int, int]]:
    """True runs of mask clipped to the window sl -> [(start, end_inclusive)]."""
    if sl is None:
        return []
    s, e = runs(mask[sl])
    off = sl.start
    return [(int(a + off), int(b - 1 + off)) for a, b in zip(s, e)]


def turn_strokes(grips: list[tuple[int, int]], dphi: np.ndarray, direction: int,
                 min_angle: float = np.radians(45)) -> tuple[list[Stroke], list[Stroke]]:
    """-> (all grip episodes as Strokes, productive strokes)."""
    cphi = np.cumsum(dphi)
    allst = []
    for s, e in grips:
        d = float(cphi[e] - cphi[s])
        allst.append(Stroke(s, e, d, productive=direction * d >= min_angle - 1e-12))
    return allst, [s for s in allst if s.productive]


def drawdown(x: np.ndarray) -> float:
    """Largest drop of x from a running maximum (>= 0)."""
    if len(x) == 0:
        return 0.0
    return float(np.max(np.maximum.accumulate(x) - x))


def release_gaps(strokes: list[Stroke], hand_contact: np.ndarray, dphi: np.ndarray, direction: int, hz: float,
                 min_release_s: float = 0.050, max_counter: float = np.radians(10)) -> list[Gap]:
    """The gaps between consecutive productive strokes, each judged as a valid release or not."""
    cphi = np.cumsum(dphi) * direction
    out = []
    for a, b in zip(strokes[:-1], strokes[1:]):
        g0, g1 = a.end + 1, b.start - 1
        if g1 < g0:
            out.append(Gap(a.end, b.start, 0.0, 0.0, False))
            continue
        s, e = runs(~hand_contact[g0:g1 + 1])
        rel = float(((e - s).max() if len(s) else 0) / hz)
        counter = drawdown(cphi[a.end:b.start + 1])
        valid = rel >= min_release_s - EPS_T and counter <= max_counter + 1e-12
        out.append(Gap(g0, g1, rel, counter, valid))
    return out


def reversal_total(dphi: np.ndarray, frames: np.ndarray, direction: int, deadband: float = np.radians(1.0)) -> float:
    """Total rotation (rad) against `direction` on the selected frames, through a play (backlash) operator of width
    `deadband` so solver jitter does not accumulate. `frames` is a bool mask; rotation is only integrated across
    consecutive selected frames."""
    frames = np.asarray(frames, bool)
    s, e = runs(frames)
    cphi = np.cumsum(dphi) * direction
    w = deadband / 2
    total = 0.0
    for a, b in zip(s, e):
        x = cphi[a:b]
        y = x[0]
        for v in x[1:]:
            ny = min(max(y, v - w), v + w)
            if ny < y:
                total += y - ny
            y = ny
    return total


def gated_increments(phi: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """dphi[t] = phi[t] - phi[t-1] where gate holds on both t-1 and t, else 0 (dphi[0] = 0)."""
    d = np.zeros(len(phi))
    if len(phi) > 1:
        ok = gate[1:] & gate[:-1]
        d[1:] = np.where(ok, np.diff(phi), 0.0)
    return d
