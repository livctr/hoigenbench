"""Fast access to the log's sparse contact records, grouped by entity pair once (100k records -> O(pairs) lookups).

c(a, b) in the rubrics = force between entity sets a and b > 0.5 N, cleaned into contact episodes (gaps < 30 ms
merged, episodes < 50 ms dropped; hmg_rubric §0). Raw (uncleaned) signals are available too.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.log import CONTACT_THRESHOLD_N, Log

from .basics import clean_episodes


def _as_list(x) -> list[str]:
    if x is None:
        return []
    return [x] if isinstance(x, str) else list(x)


class ContactTable:
    def __init__(self, log: Log):
        self.log = log
        self.T = log.T
        self.hz = log.hz
        A = log.arrays
        K = len(A.get("contact_frame", []))
        self.K = K
        self.names: list[str] = list(log.meta["entity_names"])
        self.index = {n: i for i, n in enumerate(self.names)}
        E = max(len(self.names), 1)
        if K:
            a = A["contact_a"].astype(np.int64)
            b = A["contact_b"].astype(np.int64)
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            swapped = a > b
            key = lo * E + hi
            order = np.argsort(key, kind="stable")
            self.frame = A["contact_frame"].astype(np.int64)[order]
            self.force_ = A["contact_force"].astype(np.float64)[order]
            self.point_ = A["contact_point"].astype(np.float64)[order]
            normal = A["contact_normal"].astype(np.float64)
            normal = np.where(swapped[:, None], -normal, normal)        # normals always point lo -> hi
            self.normal_ = normal[order]
            self.depth_ = (A["contact_depth"].astype(np.float64)[order] if "contact_depth" in A
                           else np.zeros(K))
            ukey, start, count = np.unique(key[order], return_index=True, return_counts=True)
            self.pair_lo = (ukey // E).astype(np.int64)
            self.pair_hi = (ukey % E).astype(np.int64)
            self.pair_start = start
            self.pair_count = count
        else:
            self.frame = np.zeros(0, np.int64)
            self.force_ = np.zeros(0)
            self.point_ = np.zeros((0, 3))
            self.normal_ = np.zeros((0, 3))
            self.depth_ = np.zeros(0)
            self.pair_lo = self.pair_hi = self.pair_start = self.pair_count = np.zeros(0, np.int64)
        self._cache: dict = {}

    # ---- ids / pairs ---------------------------------------------------------------------------------------------
    def ids(self, names) -> np.ndarray:
        return np.array([self.index[n] for n in _as_list(names) if n in self.index], dtype=np.int64)

    def pairs(self, a, b=None) -> np.ndarray:
        """Indices into the pair table of pairs between set a and set b (or anything)."""
        A = self.ids(a)
        if b is None:
            m = np.isin(self.pair_lo, A) | np.isin(self.pair_hi, A)
        else:
            B = self.ids(b)
            m = (np.isin(self.pair_lo, A) & np.isin(self.pair_hi, B)) | (np.isin(self.pair_lo, B) &
                                                                         np.isin(self.pair_hi, A))
        return np.flatnonzero(m)

    def pair_names(self, p: int) -> tuple[str, str]:
        return self.names[self.pair_lo[p]], self.names[self.pair_hi[p]]

    def records(self, a, b=None) -> np.ndarray:
        """Record indices (into this table's sorted arrays) between sets a and b."""
        ps = self.pairs(a, b)
        if len(ps) == 0:
            return np.zeros(0, np.int64)
        return np.concatenate([np.arange(self.pair_start[p], self.pair_start[p] + self.pair_count[p]) for p in ps])

    def pair_records(self, p: int) -> np.ndarray:
        return np.arange(self.pair_start[p], self.pair_start[p] + self.pair_count[p])

    # ---- per-frame signals ---------------------------------------------------------------------------------------
    def force(self, a, b=None) -> np.ndarray:
        """(T,) summed normal force between sets a and b (N)."""
        key = ("force", tuple(_as_list(a)), None if b is None else tuple(_as_list(b)))
        if key not in self._cache:
            idx = self.records(a, b)
            self._cache[key] = np.bincount(self.frame[idx], weights=self.force_[idx], minlength=self.T)[:self.T]
        return self._cache[key]

    def touch(self, a, b=None, threshold: float = CONTACT_THRESHOLD_N) -> np.ndarray:
        """(T,) raw contact: force > threshold."""
        return self.force(a, b) > threshold

    def c(self, a, b=None, threshold: float = CONTACT_THRESHOLD_N) -> np.ndarray:
        """(T,) contact episodes: raw contact cleaned (merge gaps < 30 ms, drop episodes < 50 ms)."""
        key = ("c", tuple(_as_list(a)), None if b is None else tuple(_as_list(b)), threshold)
        if key not in self._cache:
            self._cache[key] = clean_episodes(self.touch(a, b, threshold), self.hz)
        return self._cache[key]

    def c_each(self, links, b) -> np.ndarray:
        """(T, len(links)) cleaned contact of each link with set b."""
        links = _as_list(links)
        if not links:
            return np.zeros((self.T, 0), bool)
        return np.stack([self.c(l, b) for l in links], axis=1)

    def point(self, a: str, b) -> np.ndarray:
        """(T, 3) force-weighted mean contact point between entity a and set b (NaN where no record)."""
        key = ("point", a, tuple(_as_list(b)))
        if key not in self._cache:
            idx = self.records(a, b)
            out = np.full((self.T, 3), np.nan)
            if len(idx):
                f = self.frame[idx]
                w = np.maximum(self.force_[idx], 1e-9)
                W = np.bincount(f, weights=w, minlength=self.T)[:self.T]
                num = np.stack([np.bincount(f, weights=w * self.point_[idx, k], minlength=self.T)[:self.T]
                                for k in range(3)], -1)
                has = W > 0
                out[has] = num[has] / W[has, None]
            self._cache[key] = out
        return self._cache[key]

    def outward_normal(self, idx: np.ndarray, from_entity: str) -> np.ndarray:
        """Normals of records idx oriented to point away from `from_entity` (e.g. out of the table surface)."""
        e = self.index[from_entity]
        lo = np.repeat(self.pair_lo, self.pair_count)       # pair_lo per sorted record
        n = self.normal_[idx]
        return np.where((lo[idx] == e)[:, None], n, -n)

    def per_record_lo_hi(self) -> tuple[np.ndarray, np.ndarray]:
        return np.repeat(self.pair_lo, self.pair_count), np.repeat(self.pair_hi, self.pair_count)


def ffill_points(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Forward-fill NaN contact points on frames where the cleaned contact mask is on (merged gaps have no record).
    Frames outside the mask are NaN."""
    T = len(points)
    valid = ~np.isnan(points[:, 0])
    idx = np.where(valid, np.arange(T), -1)
    idx = np.maximum.accumulate(idx)
    out = np.where((idx >= 0)[:, None], points[np.maximum(idx, 0)], np.nan)
    out[~mask] = np.nan
    return out
