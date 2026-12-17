"""Physical-plausibility checks shared by all rubrics: joint limits (meta joint_ranges), penetration from
contact_depth, self-penetration between non-adjacent links (meta link_parents), speed caps, and smoothness (LDLJ).
Report-only (no rubric points): `self_penetration_geometric` / `self_penetration_run`, the self-penetration of the
subject's colliders replayed from the log, excluded pairs included (hoigenbench.sim.selfcollision).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.log import Log

from .basics import lin_speed


# ---- body structure ---------------------------------------------------------------------------------------------
def body_entities(log: Log) -> list[str]:
    """Entity names that are body links."""
    links = set(log.meta["link_names"])
    return [n for n in log.meta["entity_names"] if n in links]


def adjacent_pairs(log: Log) -> set[frozenset[str]]:
    """Parent-child link pairs from meta link_parents (adjacent links may legitimately overlap at joints)."""
    names = log.meta["link_names"]
    parents = log.meta.get("link_parents") or []
    out = set()
    for i, p in enumerate(parents):
        if p is not None and int(p) >= 0:
            out.add(frozenset((names[i], names[int(p)])))
    return out


# ---- joint limits -----------------------------------------------------------------------------------------------
def joint_limit_excess(log: Log) -> dict:
    """Largest excursion of any hinge beyond its range (rad, 0 if none) with the joint and frame."""
    q = np.asarray(log.arrays["qpos"], np.float64)
    rng = np.asarray(log.meta.get("joint_ranges") or [], np.float64)
    if q.size == 0 or rng.size == 0:
        return {"max_excess_rad": 0.0, "joint": None, "frame": None, "checked": False}
    rng = rng.reshape(-1, 2)[: q.shape[1]]
    lo, hi = rng[:, 0], rng[:, 1]
    limited = hi > lo                                     # (0, 0) or inverted = unlimited
    exc = np.maximum(lo - q, q - hi)
    exc = np.where(limited[None, :], exc, 0.0)
    exc = np.maximum(exc, 0.0)
    f, j = np.unravel_index(int(np.argmax(exc)), exc.shape)
    names = log.meta.get("joint_names") or []
    return {"max_excess_rad": float(exc[f, j]), "joint": names[j] if j < len(names) else int(j),
            "frame": int(f), "checked": True}


# ---- penetration ------------------------------------------------------------------------------------------------
def max_depth(ct, a, b) -> dict:
    """Deepest penetration (m) between entity sets a and b over the log."""
    best = {"depth": 0.0, "pair": None, "frame": None}
    for p in ct.pairs(a, b):
        idx = ct.pair_records(p)
        if len(idx) == 0:
            continue
        k = idx[int(np.argmax(ct.depth_[idx]))]
        if ct.depth_[k] > best["depth"]:
            best = {"depth": float(ct.depth_[k]), "pair": "-".join(ct.pair_names(p)), "frame": int(ct.frame[k])}
    return best


def self_penetration(ct, log: Log) -> dict:
    """Deepest penetration between two non-adjacent body links."""
    body = set(body_entities(log))
    adj = adjacent_pairs(log)
    best = {"depth": 0.0, "pair": None, "frame": None}
    for p in range(len(ct.pair_lo)):
        a, b = ct.pair_names(p)
        if a in body and b in body and frozenset((a, b)) not in adj:
            idx = ct.pair_records(p)
            k = idx[int(np.argmax(ct.depth_[idx]))]
            if ct.depth_[k] > best["depth"]:
                best = {"depth": float(ct.depth_[k]), "pair": f"{a}-{b}", "frame": int(ct.frame[k])}
    return best


def self_penetration_geometric(log: Log, model=None, scene_xml=None, stride: int = 1, pads: bool = False) -> dict:
    """Deepest penetration between non-adjacent parts of the subject, from the colliders' geometry. REPORT-ONLY: no
    rubric scores it (drink_water's M7 keeps `self_penetration`).

    `self_penetration` reads the logged contact depths, so it never sees a pair excluded from collision (an upper arm
    sinking into the chest makes no contact). This replays each logged frame (hinge angles + root pose) in the run's
    model and measures every non-adjacent pair of the subject's geoms, checked or excluded, with mj_geomDistance
    (hoigenbench.sim.selfcollision.log_penetration; pads skipped unless `pads`: their slides are not logged).
    Needs `model` (MjModel) or `scene_xml` (e.g. run_dir / "scene.xml"). Returns {depth_m, pair, geoms, frame, t,
    checked (whether MuJoCo checks that pair), worst_pairs [{pair, depth_m, frame}], per_frame_m (T,), n_pairs,
    stride}."""
    import mujoco

    from hoigenbench.sim.selfcollision import log_penetration
    if model is None:
        if scene_xml is None:
            raise ValueError("self_penetration_geometric needs model= or scene_xml=")
        model = mujoco.MjModel.from_xml_path(str(scene_xml))
    return log_penetration(model, log, stride=stride, pads=pads)


def self_penetration_run(run_dir, stride: int = 1) -> dict:
    """self_penetration_geometric for a run directory (log.npz + scene.xml), without the per-frame array."""
    from pathlib import Path
    run_dir = Path(run_dir)
    out = self_penetration_geometric(Log.load(run_dir), scene_xml=run_dir / "scene.xml", stride=stride)
    out.pop("per_frame_m", None)
    return out


# ---- speed ------------------------------------------------------------------------------------------------------
def max_speed(pos: np.ndarray, hz: float, sl: slice | None = None) -> tuple[float, int]:
    v = lin_speed(pos, hz)
    if sl is not None:
        off = sl.start
        v = v[sl]
    else:
        off = 0
    if v.size == 0:
        return 0.0, 0
    i = int(np.argmax(v))
    return float(v[i]), i + off


# ---- smoothness: log dimensionless jerk -------------------------------------------------------------------------
def filtered_derivatives(pos: np.ndarray, hz: float, cutoff_hz: float = 8.0, order: int = 2):
    """Low-pass (zero-phase Butterworth) positions, then velocity and jerk by finite differences. Filter the whole
    trajectory once, then cut segments, so segment edges carry no filter transients."""
    p = np.asarray(pos, np.float64)
    if cutoff_hz and len(p) > 3 * (order + 1) * 3 and cutoff_hz < hz / 2:
        from scipy.signal import butter, filtfilt
        b, a = butter(order, cutoff_hz / (hz / 2))
        p = filtfilt(b, a, p, axis=0)
    dt = 1.0 / hz
    v = np.gradient(p, dt, axis=0)
    acc = np.gradient(v, dt, axis=0)
    j = np.gradient(acc, dt, axis=0)
    return v, j


def ldlj(vel: np.ndarray, jerk: np.ndarray, hz: float, lo: int, hi: int) -> float:
    """Velocity-based log dimensionless jerk over frames [lo, hi]:
        LDLJ = -ln( (t2 - t1)^3 / v_peak^2 * integral |jerk|^2 dt )      (Balasubramanian et al. 2015)
    Higher (closer to 0) = smoother; a single minimum-jerk reach gives -ln(720 / 1.875^2) = -5.32."""
    if hi <= lo + 2:
        return float("nan")
    v = np.linalg.norm(vel[lo:hi + 1], axis=-1)
    vp = float(v.max())
    if vp < 1e-6:
        return float("nan")
    dur = (hi - lo) / hz
    integral = float(np.sum(np.sum(jerk[lo:hi + 1] ** 2, axis=-1)) / hz)
    dj = dur ** 3 / vp ** 2 * integral
    return float(-np.log(max(dj, 1e-12)))
