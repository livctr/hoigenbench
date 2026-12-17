"""Baseline policies: NullPolicy (hold the initial targets) and MotionPolicy (replay a motion.npz)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class NullPolicy:
    """Holds the initial PD targets for the whole episode, the channels at their defaults (anti-exploit baseline:
    should score ~0)."""

    def __init__(self, info: dict):
        self.targets = np.asarray(info["init_targets"], dtype=np.float64).copy()

    def act(self, obs: dict) -> np.ndarray:
        return self.targets.copy()


class MotionPolicy:
    """Replays `targets (T, nu)` at control_hz, one row per tick, then returns None (done).

    A motion.npz may also hold `actuator_names` (nu,) to reorder its columns to the scene's actuators, and the body v2
    channels `stiffness (T, 6)` and `grip (T, 10)` (CONTRACT.md section 10.5); without them the channels stay at
    their defaults."""

    def __init__(self, info: dict, targets: np.ndarray, actuator_names=None, stiffness=None, grip=None):
        targets = np.asarray(targets, dtype=np.float64)
        nu = len(info["actuator_names"])
        if actuator_names is not None:
            names = [str(n) for n in actuator_names]
            missing = [n for n in info["actuator_names"] if n not in names]
            if missing:
                raise ValueError(f"motion actuator_names lack {missing[:5]}{'...' if len(missing) > 5 else ''}")
            idx = [names.index(n) for n in info["actuator_names"]]
            targets = targets[:, idx]
        if targets.ndim != 2 or targets.shape[1] != nu:
            raise ValueError(f"motion targets have shape {targets.shape}, expected (T, {nu})")
        T = len(targets)
        self.channels = {}
        for key, val in (("stiffness", stiffness), ("grip", grip)):
            if val is None:
                continue
            val = np.asarray(val, dtype=np.float64)
            n = len(info[f"{'stiffness_groups' if key == 'stiffness' else 'grip_channels'}"]["names"])
            if val.shape != (T, n):
                raise ValueError(f"motion {key} has shape {val.shape}, expected ({T}, {n})")
            self.channels[key] = val
        self.targets = targets
        self.k = 0

    def act(self, obs: dict):
        if self.k >= len(self.targets):
            return None
        k = self.k
        self.k += 1
        if not self.channels:
            return self.targets[k].copy()
        return {"targets": self.targets[k].copy(), **{key: v[k].copy() for key, v in self.channels.items()}}

    @classmethod
    def from_npz(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            targets = z["targets"]
            names = z["actuator_names"] if "actuator_names" in z.files else None
            stiffness = z["stiffness"] if "stiffness" in z.files else None
            grip = z["grip"] if "grip" in z.files else None
        return lambda info: cls(info, targets, names, stiffness, grip)
