"""Impact forces between the body and light objects / surfaces against the physics step (2026-11-13).

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.impacts audit       # refsafe audit
    ... impacts tap table|cup|bottle|cyl [--v0 0.5,0.75] [--dts 2,1,0.5,0.2] [--variants base,...] [--yaws ...]
    ... impacts events [--kinds drop,setdown,land]      # skin drops, object set-downs, hand landings
    ... impacts cost [--dts 2,1,0.5]                    # drink_water with water through Env
    ... impacts calib --dt 1 [--light-tips]            # static calibrations at another step
    ... impacts cup --dt 0.5 --seed N [--light-tips]   # cup_of_water's unassisted wrap at another step
    ... impacts functional --dt 0.5                     # the functional suite's support / contact groups
    ... impacts segment --dt 0.5 [--water]              # build + short segment, determinism
    ... impacts summary                                 # results/body_v3/smplx/impacts/summary.{md,json}

Question: how much of a contact's impact peak is the 2 ms physics step (MuJoCo implicitfast, CG, noslip 10, body
preset v3), what is the converged answer, how does it compare with people, and what would fix it. Every event below is
run on ONE compiled scene with `model.opt.timestep` changed at run time (MuJoCo applies refsafe -- solref time constants
clamped to >= 2 dt -- per step, from opt.timestep): the start state (settled at 2 ms) is then bit-identical across dt,
and only the step differs. dt 0.2 ms is the converged numerical reference. Regressions (cup, functional, segment, cost)
use the real build path instead (`scene_dt`: episode.sim_dt on every build_scene call).

Measured per event (`series_metrics`): the summed normal force between the two sides every physics step (the force the
solver applied over that step), from the first touch: the raw per-step peak, the same force low-pass filtered the way
the human reference was (fingertip taps: Jindrich et al. 2003, 10 kHz, 20th-order Hamming FIR at 500 Hz: `fir500`;
the force is resampled onto a 0.1 ms grid as a zero-order hold first, so every dt sees the same filter), the impulse of
the first contact episode and of its first 10 ms, its duration, the deepest raw penetration, the time to peak,
separations and rebound.

Events (rigs on drink_water's scene, SMPL-X neutral, preset v3, no water):
  tap table   index fingertip tap, palm down, the tip coasting onto the table top (MCP servo torque zero from launch
              through the impact window: the impact is the finger's momentum, as in the first < 5 ms of a human tap)
  tap cup     the same finger moving sideways (forearm turned so the pad faces horizontally) onto the side wall of
              drink_water's free cup (0.2 kg; a ring of 20 boxes), at several contact points (cup yaws)
  tap bottle  ... onto the free bottle (no water: its water's mass in the shell; the cap moved with it)
  tap cyl     ... onto a smooth free cylinder of the cup's radius, height and mass (control: no faceted wall)
  drop_*      a 0.2 kg sphere (r 20 mm) dropped 10 cm on the forearm / thigh / back of the hand / table
              (tools/skin_study.py's probe and protocol)
  setdown_*   the free cup / bottle landing upright on the table at 0.2 and 0.5 m/s (object-table contact)
  land_*      the right hand, palm down, landing on the table top / its own thigh at 0.5 m/s (arm servos coasting)
Sensitivity variants (`TAP_VARIANTS`, run-time model edits, `apply_mods`): finger armature scaled / zero, the armature
rule re-applied at the run's step for the whole body, light tip pads (contact_model.TIP_LIGHT_V3), impratio 1, a softer
hand contact.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "body_v3" / "smplx" / "impacts"
DTS = (0.002, 0.001, 0.0005, 0.0002)
GRID = 1e-4                     # s: the common resampling grid of the filtered metrics (10 kHz, Jindrich's rate)


# =====================================================================================================================
# measurement
# =====================================================================================================================
def body_mask(m, bodies) -> np.ndarray:
    """Boolean mask over bodies: the named bodies and every descendant."""
    ids = {m.body(b).id if isinstance(b, str) else int(b) for b in bodies}
    mask = np.zeros(m.nbody, bool)
    for b in range(m.nbody):
        a = b
        while a > 0 and a not in ids:
            a = int(m.body_parentid[a])
        mask[b] = a in ids and (a > 0 or 0 in ids)
    return mask


def contact_sum(m, d, A: np.ndarray, B: np.ndarray) -> tuple[float, float, int]:
    """(summed normal force N, deepest raw penetration m, n) of the active contacts between body masks A and B."""
    F, pen, n = 0.0, 0.0, 0
    gb = m.geom_bodyid
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = gb[c.geom1], gb[c.geom2]
        if not ((A[b1] and B[b2]) or (A[b2] and B[b1])):
            continue
        if c.efc_address >= 0:
            F += float(d.efc_force[c.efc_address])          # elliptic cone: the normal row's force
        pen = max(pen, -float(c.dist))
        n += 1
    return F, pen, n


def hamming_fir(fc: float = 500.0, order: int = 20, fs: float = 1.0 / GRID) -> np.ndarray:
    """Linear-phase FIR low-pass (Hamming window), Jindrich et al. 2003's filter (20th order, 500 Hz at 10 kHz)."""
    from scipy.signal import firwin
    return firwin(order + 1, fc, fs=fs, window="hamming")


def zoh_grid(t: np.ndarray, F: np.ndarray, dt: float, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
    """The per-step force as a zero-order hold over each step [t_k - dt, t_k] (t_k = the time after the step),
    sampled on a GRID-spaced grid from t0 to t1."""
    g = np.arange(t0, t1, GRID) + 0.5 * GRID
    idx = np.searchsorted(t, g, side="left")              # first step ending at or after the grid point
    ok = (idx < len(t)) & (g >= t[0] - dt)
    out = np.zeros_like(g)
    out[ok] = F[idx[ok]]
    return g, out


def filtered(t, F, dt, fc: float = 500.0, kind: str = "fir") -> tuple[np.ndarray, np.ndarray]:
    """The force through a low-pass: "fir" = Jindrich's 20th-order Hamming FIR (applied once, its 10-sample group delay
    removed); "bw2" = a zero-phase 2nd-order Butterworth (filtfilt)."""
    from scipy.signal import butter, filtfilt
    g, y = zoh_grid(t, F, dt, float(t[0]) - dt - 0.02, float(t[-1]))
    if kind == "fir":
        h = hamming_fir(fc)
        z = np.convolve(y, h)[len(h) // 2: len(h) // 2 + len(y)]
    else:
        b, a = butter(2, fc, fs=1.0 / GRID)
        z = filtfilt(b, a, y)
    return g, z


def series_metrics(t, F, pen, dt: float, extra: dict | None = None, window: float = 0.1) -> dict:
    """Impact metrics of a per-step force series (t = time after each step). The first episode runs from the first step
    with force to the first >= 2 ms without force (or `window` s)."""
    t, F, pen = (np.asarray(x, float) for x in (t, F, pen))
    on = np.nonzero(F > 1e-6)[0]
    if not len(on):
        return {"error": "no contact"}
    i0 = int(on[0])
    gap = max(1, int(round(0.002 / dt)))
    i1 = len(F)
    zero = 0
    for i in range(i0, len(F)):
        zero = zero + 1 if F[i] <= 1e-6 else 0
        if zero >= gap or t[i] - t[i0] > window:
            i1 = i - zero + 1 if zero >= gap else i
            break
    ep = slice(i0, i1)
    tc = t[i0] - dt                                        # the start of the first step with force
    k = i0 + int(np.argmax(F[ep]))
    w = slice(i0, min(len(F), i0 + int(round(window / dt))))
    out = {"dt_ms": dt * 1e3, "peak_raw_N": float(F[ep].max()), "t_peak_ms": float((t[k] - tc) * 1e3),
           "peak_first5ms_N": float(F[i0:i0 + max(1, int(round(0.005 / dt)))].max()),
           "impulse_Ns": float(F[ep].sum() * dt), "duration_ms": float((i1 - i0) * dt * 1e3),
           "pen_max_mm": float(pen[w].max() * 1e3),
           "separations": int(np.sum(np.diff((F[w] > 1e-6).astype(int)) == -1)),
           "impulse_window_Ns": float(F[w].sum() * dt),
           "impulse_10ms_Ns": float(F[i0:i0 + max(1, int(round(0.010 / dt)))].sum() * dt)}
    sl = slice(max(0, i0 - int(round(0.02 / dt))), min(len(F), i0 + int(round(window / dt))))
    for name, fc, kind in (("fir500", 500.0, "fir"), ("bw200", 200.0, "bw2"), ("bw100", 100.0, "bw2")):
        g, z = filtered(t[sl], F[sl], dt, fc, kind)
        m5 = (g >= tc) & (g <= tc + 0.005)
        out[f"peak_{name}_N"] = float(z.max())
        out[f"peak_{name}_first5ms_N"] = float(z[m5].max()) if m5.any() else float("nan")
        out[f"t_peak_{name}_ms"] = float((g[int(np.argmax(z))] - tc) * 1e3)
    out.update(extra or {})
    return out


def finite(m, d) -> bool:
    W = mujoco.mjtWarning
    return bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
                and not any(d.warning[w].number > 0 for w in (W.mjWARN_BADQACC, W.mjWARN_BADQPOS, W.mjWARN_BADQVEL)))


@contextlib.contextmanager
def scene_dt(dt: float | None):
    """Every build_scene call inside the block gets episode.sim_dt = dt (None: unchanged): the real build path (the scene
    XML's timestep and the initial state settled at that step), for rigs in other modules."""
    import hoigenbench.sim.scene as S
    orig = S.build_scene
    if dt is None:
        yield
        return

    def patched(task, overrides=None, pose=None):
        ov = dict(overrides or {})
        ov["episode"] = {**(ov.get("episode") or {}), "sim_dt": float(dt)}
        return orig(task, ov, pose)
    S.build_scene = patched
    try:
        yield
    finally:
        S.build_scene = orig


def write(name: str, res: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(res, indent=1, default=_json_default))
    return p


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# =====================================================================================================================
# refsafe audit: every solref of the compiled model whose time constant is below 4 ms
# =====================================================================================================================
def _name(m, obj, i) -> str:
    return mujoco.mj_id2name(m, obj, int(i)) or f"#{int(i)}"


def _eff(tc: float, dt: float) -> float:
    return max(tc, 2.0 * dt)


def _row(kind: str, names: list[str], sr) -> dict:
    tc, zeta = float(sr[0]), float(sr[1])
    out = {"kind": kind, "n": len(names), "examples": names[:6], "solref": [round(tc, 6), round(zeta, 6)]}
    if tc > 0:
        e2, e1 = _eff(tc, 0.002), _eff(tc, 0.001)
        out.update({"tc_eff_2ms": e2, "tc_eff_1ms": e1, "K_ratio_1ms_vs_2ms": (e2 / e1) ** 2, "B_ratio_1ms_vs_2ms": e2 / e1})
    else:
        out.update({"direct": True, "K_ratio_1ms_vs_2ms": 1.0, "B_ratio_1ms_vs_2ms": 1.0})
    return out


def _group(kind, items) -> list[dict]:
    """items: [(name, solref)] -> rows per distinct solref."""
    by: dict[tuple, list[str]] = {}
    for n, sr in items:
        by.setdefault((round(float(sr[0]), 7), round(float(sr[1]), 7)), []).append(n)
    return [_row(kind, v, k) for k, v in sorted(by.items())]


def mix_solref(m, g1: int, g2: int) -> tuple[np.ndarray, str]:
    """MuJoCo's combined solref of two geoms (no explicit pair): the higher priority's own; equal priority: solmix-
    weighted average, or the element-wise minimum when either is direct (negative)."""
    p1, p2 = int(m.geom_priority[g1]), int(m.geom_priority[g2])
    s1, s2 = m.geom_solref[g1].copy(), m.geom_solref[g2].copy()
    if p1 != p2:
        return (s1 if p1 > p2 else s2), "priority"
    if s1[0] <= 0 or s2[0] <= 0:
        return np.minimum(s1, s2), "min (direct)"
    a, b = float(m.geom_solmix[g1]), float(m.geom_solmix[g2])
    w = 0.5 if a + b < 1e-12 else a / (a + b)
    return w * s1 + (1 - w) * s2, f"solmix {w:.3f}"


def audit_model(m, label: str = "") -> dict:
    """Every solref of a compiled model, grouped by element kind, with what dt 1 ms does to it (refsafe: a positive
    time constant tc is used as max(tc, 2 dt); K ~ 1 / tc^2, B ~ 1 / tc). Lists contact classes from geom pairs that
    can collide (the combined solref) by entity pairs."""
    O = mujoco.mjtObj
    rows: list[dict] = []
    lim = [(_name(m, O.mjOBJ_JOINT, j), m.jnt_solref[j]) for j in range(m.njnt) if m.jnt_limited[j]]
    rows += _group("joint limit", lim)
    fr = [(_name(m, O.mjOBJ_JOINT, m.dof_jntid[i]), m.dof_solref[i]) for i in range(m.nv) if m.dof_frictionloss[i] > 0]
    rows += _group("dof frictionloss", fr)
    tl = [(_name(m, O.mjOBJ_TENDON, i), m.tendon_solref_lim[i]) for i in range(m.ntendon) if m.tendon_limited[i]]
    rows += _group("tendon limit", tl)
    tf = [(_name(m, O.mjOBJ_TENDON, i), m.tendon_solref_fri[i]) for i in range(m.ntendon) if m.tendon_frictionloss[i] > 0]
    rows += _group("tendon frictionloss", tf)
    eq = [(_name(m, O.mjOBJ_EQUALITY, i), m.eq_solref[i]) for i in range(m.neq)]
    rows += _group("equality", eq)
    pr = [(f"{_name(m, O.mjOBJ_GEOM, m.pair_geom1[i])}|{_name(m, O.mjOBJ_GEOM, m.pair_geom2[i])}", m.pair_solref[i])
          for i in range(m.npair)]
    rows += _group("explicit pair", pr)
    col = [i for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]]
    rows += _group("geom (own)", [(_name(m, O.mjOBJ_GEOM, g), m.geom_solref[g]) for g in col])
    out = {"label": label, "timestep": float(m.opt.timestep), "refsafe": not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_REFSAFE),
           "rows": rows}
    out["below_4ms"] = [r for r in rows if r["solref"][0] > 0 and r["solref"][0] < 0.004 - 1e-9]
    out["at_4ms"] = [r for r in rows if abs(r["solref"][0] - 0.004) < 1e-9]
    return out


def contact_classes(sc, m) -> list[dict]:
    """The combined solref of every entity-pair class that can touch (geom pairs passing contype / conaffinity, not
    excluded, no explicit pair), one representative per (entity a, entity b, solref)."""
    ent = sc.entities
    ge = sc.geom_entity
    ex = set()
    for i in range(m.nexclude):
        sig = int(m.exclude_signature[i])
        ex.add((sig >> 16, sig & 0xFFFF))
    pairs = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(m.pair_geom1, m.pair_geom2)}
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    seen: dict[tuple, dict] = {}
    for i, g1 in enumerate(col):
        for g2 in col[i + 1:]:
            if not ((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])):
                continue
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if b1 == b2 or (min(b1, b2), max(b1, b2)) in ex or (min(g1, g2), max(g1, g2)) in pairs:
                continue
            if m.body_weldid[b1] == m.body_weldid[b2]:
                continue
            e1, e2 = ge[g1], ge[g2]
            n1 = ent[e1] if e1 >= 0 else "world"
            n2 = ent[e2] if e2 >= 0 else "world"
            if n1 == n2 and n1 not in ("water",):
                continue
            sr, how = mix_solref(m, g1, g2)
            key = (*sorted((n1, n2)), round(float(sr[0]), 6), round(float(sr[1]), 6))
            if key not in seen:
                seen[key] = {"a": key[0], "b": key[1], "solref": [key[2], key[3]], "rule": how, "n": 0,
                             "example": f"{_name(m, mujoco.mjtObj.mjOBJ_GEOM, g1)}|{_name(m, mujoco.mjtObj.mjOBJ_GEOM, g2)}"}
            seen[key]["n"] += 1
    rows = list(seen.values())
    for r in rows:
        r.update({k: v for k, v in _row("contact", [], r["solref"]).items() if k.startswith(("tc_eff", "K_", "B_", "direct"))})
    return rows


def audit(water: bool = True) -> dict:
    """Refsafe audit of drink_water's compiled scene (SMPL-X neutral, preset v3, with / without water)."""
    from hoigenbench.sim.env import no_water_overrides
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    ov = None if water else no_water_overrides(task)
    sc = build_scene(task, ov)
    m = sc.model
    res = audit_model(m, "drink_water" + ("" if water else " (no water)"))
    # human-human contacts: active pairs at the settled start are explicit pairs (above); contact classes by entity:
    t0 = time.perf_counter()
    if not water:
        res["contact_classes"] = contact_classes(sc, m)
        res["contact_classes_s"] = time.perf_counter() - t0
    return res


# =====================================================================================================================
# rigs
# =====================================================================================================================
def geom_mask_bodies(m, bodies) -> np.ndarray:
    bm = body_mask(m, bodies)
    return bm[m.geom_bodyid]


def geom_mask_entity(sc, names) -> np.ndarray:
    idx = [sc.entities.index(n) for n in names if n in sc.entities]
    return np.isin(sc.geom_entity, idx)


def geom_contact_sum(m, d, GA: np.ndarray, GB: np.ndarray) -> tuple[float, float, int]:
    """contact_sum over geom masks."""
    F, pen, n = 0.0, 0.0, 0
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = c.geom1, c.geom2
        if not ((GA[g1] and GB[g2]) or (GA[g2] and GB[g1])):
            continue
        if c.efc_address >= 0:
            F += float(d.efc_force[c.efc_address])
        pen = max(pen, -float(c.dist))
        n += 1
    return F, pen, n


def min_dist(m, d, ga, gb, cutoff: float = 0.05) -> float:
    fp = np.zeros(6)
    best = cutoff
    for a in ga:
        for b in gb:
            best = min(best, mujoco.mj_geomDistance(m, d, int(a), int(b), cutoff, fp))
    return best


def _colliding(m, g: np.ndarray) -> np.ndarray:
    pairs = set(m.pair_geom1.tolist()) | set(m.pair_geom2.tolist())
    return np.array([int(x) for x in g if m.geom_contype[x] or m.geom_conaffinity[x] or int(x) in pairs], int)


class Coast:
    """Zero servo torque on the named position actuators (ctrl = q + kv / kp qdot each step): the joint coasts."""

    def __init__(self, rig, names):
        m = rig.m
        self.idx = [rig.aidx[n] for n in names]
        self.q = [int(rig.sc.joint_qadr[rig.sc.actuator_joint[i]]) for i in self.idx]
        self.v = [int(rig.sc.joint_dadr[rig.sc.actuator_joint[i]]) for i in self.idx]
        self.m = m

    def apply(self, d):
        m = self.m
        for i, qa, da in zip(self.idx, self.q, self.v):
            kp, kv = float(m.actuator_gainprm[i, 0]), -float(m.actuator_biasprm[i, 2])
            d.ctrl[i] = float(d.qpos[qa]) + (kv / kp) * float(d.qvel[da]) if kp > 0 else d.ctrl[i]


TAP_SIDE_POSE = {"R_forearm_pron": 5.0, "R_wrist_flex": -5.0, "R_wrist_dev": 0.0}

# control object: a smooth free cylinder with the cup's outer radius, height and mass and the props' contact parameters
# (cup.PROP_CONTACT), standing where the cup stands: the same light object without the cup's faceted ring-of-boxes wall
CYL = {"radius": 0.0363, "half": 0.05, "mass": 0.2}
PROP_ATTR = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'


def _register_cyl() -> str:
    from hoigenbench.sim.objects.base import REGISTRY, ObjectParts, register
    tname = "_impact_cyl"
    if tname not in REGISTRY:
        @register(tname)
        def _cyl(name, params, ctx):
            p = ctx.pos if ctx.pos is not None else np.zeros(3)
            z = (ctx.table_top_z or 0.74) + CYL["half"]
            xml = (f'<body name="{name}" pos="{p[0]:.6g} {p[1]:.6g} {z:.6g}"><freejoint name="{name}_free"/>'
                   f'<geom name="{name}_g" type="cylinder" size="{CYL["radius"]} {CYL["half"]}" mass="{CYL["mass"]}" '
                   f'{PROP_ATTR} contype="8" conaffinity="13" rgba="0.6 0.8 0.9 1"/></body>')
            return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name})
    return tname


def tap_rig(surface: str = "table"):
    """drink_water's scene (SMPL-X neutral, preset v3, no water) with the right hand pointing over the table: palm down
    with the index tip <= 25 mm over the top (surface "table"), or the forearm near neutral (thumb up, MCP flexion
    moves the tip medially, horizontally) with the tip ~40 mm over the top (surfaces "cup" / "bottle"; the object is
    placed later). Returns (rig, info)."""
    from hoigenbench.validation.functional import Rig
    from hoigenbench.validation import functional_support as FS
    objs = () if surface in ("table", "cyl") else (surface,)
    extra = None
    if surface == "cyl":
        extra = {"scene": {"objects": [{"name": "cyl", "type": _register_cyl(), "on_table": [0.13, 0.22]}]}}
    rig = Rig("smplx_v3", objects=objs, extra=extra)
    tipg = _colliding(rig.m, np.nonzero(geom_mask_bodies(rig.m, ["RightHandIndex4"]))[0])
    tableg = rig.entity_geoms(["table"])
    rig.reset()
    if surface != "table":
        _park(rig, surface)
    side = surface != "table"
    pose = {"R_shoulder_flex": 80.0, "R_elbow_flex": 30.0, "R_forearm_pron": 85.0, "R_wrist_flex": -10.0,
            "R_index_mcp_flex": 0.0, "R_index_curl": 10.0, **FS.POINTING}
    if side:
        pose.update(TAP_SIDE_POSE)
        pose["R_forearm_pron"] = _pron_horizontal(rig)
    want = 0.050 if side else 0.012
    for abd in FS.ABDUCTIONS:
        rig.reset()
        if side:
            _park(rig, surface)
        rig.move({**FS.OVERHEAD, "R_shoulder_abd": abd}, 1.5, hold=0.3)
        rig.move(pose, 1.0, hold=0.3)
        for flex in np.arange(80.0, 5.0, -0.5):
            if min_dist(rig.m, rig.d, tipg, tableg, 0.2) <= want:
                break
            rig.move({"R_shoulder_flex": float(flex)}, 0.04)
        if not side:
            rig.hold_here(("R_",))
        rig.run(0.5)
        g0 = min_dist(rig.m, rig.d, tipg, tableg, 0.2)
        if 0.0 < g0 <= want + 0.03 and rig.contacts(["RightHandIndex4"], ["table"])["F"] <= 0.05:
            break
    else:
        raise RuntimeError(f"tap_rig({surface}): could not place the tip")
    return rig, {"abd": abd, "tip_table_gap_mm": g0 * 1e3}


def _pron_horizontal(rig) -> float:
    """The forearm rotation (deg) at which the index pad's normal is horizontal in the side-tap pose (kinematics of the
    posed arm: shoulder flexion 40, abduction 40, elbow 30, wrist -5)."""
    m = rig.m
    d = mujoco.MjData(m)
    d.qpos[:] = rig.d.qpos
    set_q = lambda j, deg: d.qpos.__setitem__(int(rig.sc.joint_qadr[rig.jidx[j]]), math.radians(deg))
    for j, v in (("R_shoulder_flex", 40.0), ("R_shoulder_abd", 40.0), ("R_elbow_flex", 30.0), ("R_wrist_flex", -5.0),
                 ("R_wrist_dev", 0.0), ("R_index_mcp_flex", 0.0)):
        set_q(j, v)
    pad = m.body("RightHandIndex4_pad").id
    ax = m.jnt_axis[m.joint("RightHandIndex4_pad_slide").id]
    lo, hi = rig.sc.joint_ranges[rig.jidx["R_forearm_pron"]]
    best = None
    for a in np.linspace(math.degrees(lo), math.degrees(hi), 61):
        set_q("R_forearm_pron", a)
        mujoco.mj_kinematics(m, d)
        az = abs(float((d.xmat[pad].reshape(3, 3) @ ax)[2]))
        if best is None or az < best[0]:
            best = (az, float(a))
    return best[1]


def _park(rig, name: str, xyz=(1.2, -0.6, 0.0005)) -> None:
    m, d = rig.m, rig.d
    b = m.body(name).id
    jq = m.jnt_qposadr[m.body_jntadr[b]]
    jv = m.jnt_dofadr[m.body_jntadr[b]]
    d.qpos[jq:jq + 3] = xyz
    d.qpos[jq + 3:jq + 7] = [1, 0, 0, 0]
    d.qvel[jv:jv + 6] = 0
    mujoco.mj_forward(m, d)


def _riders(rig, name: str) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Free bodies that move with object `name` (the bottle's cap): (qpos adr, dof adr, position and orientation in
    the object's frame at the initial state)."""
    from hoigenbench.sim.objects._geom import quat_to_mat
    m = rig.m
    if name != "bottle" or mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cap") < 0:
        return []
    b, jq, _ = _object_free(rig, name)
    c, cq, cv = _object_free(rig, "cap")
    q0 = rig.qpos0
    Rb = quat_to_mat(q0[jq + 3:jq + 7])
    rel_p = Rb.T @ (q0[cq:cq + 3] - q0[jq:jq + 3])
    rel_R = Rb.T @ quat_to_mat(q0[cq + 3:cq + 7])
    return [(cq, cv, rel_p, rel_R)]


def _place(rig, b, jq, pos, quat, rides) -> None:
    from hoigenbench.sim.objects._geom import quat_to_mat
    d = rig.d
    d.qpos[jq:jq + 3] = pos
    d.qpos[jq + 3:jq + 7] = quat
    R = quat_to_mat(np.asarray(quat, float))
    for cq, cv, rp, rR in rides:
        d.qpos[cq:cq + 3] = np.asarray(pos) + R @ rp
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R @ rR).ravel())
        d.qpos[cq + 3:cq + 7] = q
        d.qvel[cv:cv + 6] = 0


def _object_free(rig, name):
    m = rig.m
    b = m.body(name).id
    j = m.body_jntadr[b]
    return b, int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])


def tap_launch(rig, surface: str, z_obj: float | None = None, yaw_deg: float = 0.0):
    """From the posed rig: the index MCP angle at which the tip is 1 mm from the surface along its flexion path (the
    object, for cup / bottle, placed upright on the table in that path), and the MCP's tip-normal lever dgap/dq.
    Returns a launch dict (qpos snapshot etc.)."""
    m, d = rig.m, rig.d
    tipg = _colliding(m, np.nonzero(geom_mask_bodies(m, ["RightHandIndex4"]))[0])
    qa = int(rig.sc.joint_qadr[rig.jidx["R_index_mcp_flex"]])
    if surface == "table":
        tg = rig.entity_geoms(["table"])
    else:
        b, jq, jv = _object_free(rig, surface)
        tg = _colliding(m, np.nonzero(geom_mask_bodies(m, [surface]))[0])
        # the pad centre's velocity direction under MCP flexion (horizontal part): place the object along it
        pad = m.body("RightHandIndex4_pad").id
        jac = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jac, None, pad)
        u = jac[:, int(rig.sc.joint_dadr[rig.jidx["R_index_mcp_flex"]])].copy()
        uh = np.array([u[0], u[1], 0.0])
        uh /= np.linalg.norm(uh)
        p = d.xpos[pad].copy()
        z_rest = float(rig.qpos0[jq + 2]) if z_obj is None else z_obj     # resting on the table (initial state)
        lo, hi = 0.0, 0.25
        qz = [math.cos(math.radians(yaw_deg) / 2), 0.0, 0.0, math.sin(math.radians(yaw_deg) / 2)]

        rides = _riders(rig, surface)                    # free bodies welded to the object (the bottle's cap)

        def gap_at(s):
            _place(rig, b, jq, [p[0] + s * uh[0], p[1] + s * uh[1], z_rest], qz, rides)
            mujoco.mj_kinematics(m, d)
            return min_dist(m, d, tipg, tg, 0.3)
        # move the object out along u until the finger's path is clear by ~8 mm at the current angle, then the MCP
        # angle sets the 1 mm gap below
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if gap_at(mid) < 0.008 else (lo, mid)
        gap_at(hi)
        d.qvel[jv:jv + 6] = 0
        mujoco.mj_forward(m, d)
    q0 = float(d.qpos[qa])

    def gap(a):
        d.qpos[qa] = a
        mujoco.mj_kinematics(m, d)
        return min_dist(m, d, tipg, tg, 0.3)
    if gap(q0 + math.radians(40)) > 0:
        d.qpos[qa] = q0
        mujoco.mj_forward(m, d)
        raise RuntimeError("the tip does not reach the surface within +40 deg")
    lo, hi = q0, q0 + math.radians(40)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) > 0.001 else (lo, mid)
    a1 = 0.5 * (lo + hi)
    h = 1e-4
    lever = (gap(a1 - h) - gap(a1 + h)) / (2 * h)        # m/rad: closing speed per MCP rad/s
    d.qpos[qa] = a1
    mujoco.mj_forward(m, d)
    return {"mcp_launch_deg": math.degrees(a1), "mcp_start_deg": math.degrees(q0), "lever_m_per_rad": lever,
            "qpos": d.qpos.copy(), "ctrl": d.ctrl.copy(), "target_geoms": tg, "finger_geoms": tipg}


def run_tap(rig, launch: dict, surface: str, v0: float, dt: float, T: float = 0.12, coast_T: float = 0.04,
            mods: dict | None = None) -> dict:
    """The tap at step dt: MCP velocity so that the tip closes at v0, every MCP servo coasting (zero torque) for
    coast_T after launch, then retracted toward the start angle; T s recorded. mods: run-time model edits (see
    apply_mods)."""
    m, d = rig.m, rig.d
    if mods and mods.get("armature_rule") is True:
        mods = {**mods, "armature_rule": dt / 0.002}
    saved = apply_mods(m, mods)
    m.opt.timestep = dt
    try:
        rig.reset(qpos=launch["qpos"], qvel=np.zeros(m.nv), ctrl=launch["ctrl"])
        da = int(rig.sc.joint_dadr[rig.jidx["R_index_mcp_flex"]])
        qa = int(rig.sc.joint_qadr[rig.jidx["R_index_mcp_flex"]])
        w0 = v0 / launch["lever_m_per_rad"]
        d.qvel[da] = w0
        mujoco.mj_forward(m, d)
        coast = Coast(rig, ["R_index_mcp_flex"])
        GA = geom_mask_bodies(m, ["RightHandIndex2"])
        GB = np.zeros(m.ngeom, bool)
        GB[launch["target_geoms"]] = True
        pad_j = m.joint("RightHandIndex4_pad_slide")
        pq = int(m.jnt_qposadr[pad_j.id])
        obj = None if surface == "table" else _object_free(rig, surface)
        p_obj0 = d.xpos[obj[0]].copy() if obj else None
        a_start = math.radians(launch["mcp_start_deg"])
        n = int(round(T / dt))
        rec = np.zeros((n, 6))
        t0 = time.perf_counter()
        for k in range(n):
            if k * dt < coast_T:
                coast.apply(d)
            else:
                d.ctrl[rig.aidx["R_index_mcp_flex"]] = a_start
            rig.step(1)
            F, pen, _ = geom_contact_sum(m, d, GA, GB)
            rec[k] = (d.time, F, pen, -float(d.qpos[pq]), float(d.qvel[da]),
                      float(np.linalg.norm(d.xpos[obj[0]] - p_obj0)) if obj else 0.0)
        wall = time.perf_counter() - t0
        t, F, pen, comp, w, disp = rec.T
        res = series_metrics(t - t[0] + dt, F, pen, dt, window=0.06)
        on = np.nonzero(F > 1e-6)[0]
        i0 = int(on[0]) if len(on) else 0
        res.update({"surface": surface, "v0_m_s": v0, "mcp_w0_deg_s": math.degrees(w0),
                    "mcp_w_at_touch_deg_s": math.degrees(float(w[max(i0 - 1, 0)])),
                    "tip_speed_at_touch_m_s": float(w[max(i0 - 1, 0)]) * launch["lever_m_per_rad"],
                    "pad_comp_max_mm": float(comp.max() * 1e3),
                    "pad_comp_at_peak_mm": float(comp[i0 + int(np.argmax(F[i0:i0 + int(0.03 / dt)]))] * 1e3) if len(on) else 0.0,
                    "obj_disp_max_mm": float(disp.max() * 1e3), "obj_disp_end_mm": float(disp[-1] * 1e3),
                    "finite": finite(m, d), "wall_s": wall, "ms_per_step": 1e3 * wall / n, "mods": mods or {}})
        res["_series"] = {"t": (t - t[0] + dt).tolist(), "F": F.tolist(), "pen": pen.tolist(), "comp": comp.tolist()}
        return res
    finally:
        m.opt.timestep = 0.002
        restore_mods(m, saved)


def apply_mods(m, mods: dict | None):
    """Run-time model edits for sensitivity runs; returns what to restore. Keys:
    finger_armature: "zero" | "dt" (the armature rule at the run's dt: x dt / 2 ms, minus nothing) | float scale on
    every right-hand finger hinge; pad_armature: kg on every pad slide (the pads' own 0.03 / 0.05); pad_damping: N s/m
    on every pad slide; hand_solref: (tc, zeta) on every geom of the hand (priority 1: governs hand-object contacts)."""
    if not mods:
        return None
    saved = {"opt": (m.opt.impratio, m.opt.noslip_iterations),
             "dof_armature": m.dof_armature.copy(), "dof_damping": m.dof_damping.copy(),
             "geom_solref": m.geom_solref.copy(), "geom_solimp": m.geom_solimp.copy(),
             "jnt_solref": m.jnt_solref.copy(), "jnt_solimp": m.jnt_solimp.copy()}
    hand = []
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if nm.startswith("R_") and any(f in nm for f in ("index", "middle", "ring", "little", "thumb")):
            hand.append(int(m.jnt_dofadr[j]))
    slides = [int(m.jnt_dofadr[j]) for j in range(m.njnt)
              if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").endswith("_pad_slide")]
    if mods.get("impratio") is not None:
        m.opt.impratio = float(mods["impratio"])
    if mods.get("noslip") is not None:
        m.opt.noslip_iterations = int(mods["noslip"])
    fa = mods.get("finger_armature")
    if fa is not None:
        if fa == "zero":
            m.dof_armature[hand] = 0.0
        else:
            m.dof_armature[hand] *= float(fa)
    if mods.get("pad_armature") is not None:
        m.dof_armature[slides] = float(mods["pad_armature"])
    if mods.get("pad_damping") is not None:
        m.dof_damping[slides] = float(mods["pad_damping"])
    if mods.get("armature_rule") is not None:   # joint_dynamics' armature rule re-applied at step h = s x 2 ms
        _armature_rule(m, float(mods["armature_rule"]))
    tip = mods.get("tip_pad")                 # {"armature", "damping", "solref", "solimp"} on the tip pads' slides
    if tip:
        for j in range(m.njnt):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if nm.endswith("4_pad_slide") or nm.endswith("Thumb3_pad_slide"):
                da = int(m.jnt_dofadr[j])
                if "armature" in tip:
                    m.dof_armature[da] = float(tip["armature"])
                if "damping" in tip:
                    m.dof_damping[da] = float(tip["damping"])
                if "solref" in tip:
                    m.jnt_solref[j] = tip["solref"]
                if "solimp" in tip:
                    m.jnt_solimp[j] = tip["solimp"]
    if mods.get("hand_solref") is not None or mods.get("hand_solimp") is not None:
        hb = body_mask(m, ["RightHand"])
        g = np.nonzero(hb[m.geom_bodyid])[0]
        if mods.get("hand_solref") is not None:
            m.geom_solref[g] = mods["hand_solref"]
        if mods.get("hand_solimp") is not None:
            m.geom_solimp[g] = mods["hand_solimp"]
    _refresh(m)
    return saved


def _armature_rule(m, scale: float) -> None:
    """joint_dynamics.armature at step scale x 2 ms for every body hinge that carries rule armature: the rule is
    arm = max(0, h c_max / R_MAX - I) with I the hinge's own inertia (diagonal of M at the current pose minus its
    armature), so h c_max / R_MAX = arm + I and the new armature is max(floor, scale (arm + I) - I). Pad dofs, the free
    root and hinges without armature are left alone; the cervical floor (joint_dynamics.ARMATURE_FLOOR) is kept."""
    floor = 0.005                               # joint_dynamics.ARMATURE_FLOOR (the cervical chain)
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or "_pad_" in nm or not nm[:2] in ("R_", "L_") and \
                not any(nm.startswith(p) for p in ("Spine", "Chest", "Neck", "Head", "Hips")):
            continue
        da = int(m.jnt_dofadr[j])
        arm = float(m.dof_armature[da])
        if arm <= 0:
            continue
        I = max(float(M[da, da]) - arm, 0.0)
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[j])) or ""
        fl = floor if bn in ("Neck1", "Neck2", "Head") else 0.0
        m.dof_armature[da] = max(fl, scale * (arm + I) - I, 0.0)


def _refresh(m):
    """After armature edits: MuJoCo's dof / body invweight0 (the constraints' regularisation) from the new inertia, and
    the dynamic pads' runtime rebuilt from the model."""
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    from hoigenbench.sim import pads as _P
    _P._RUNTIME.pop(id(m), None)


def restore_mods(m, saved):
    if saved:
        for k, v in saved.items():
            if k == "opt":
                m.opt.impratio, m.opt.noslip_iterations = v
            else:
                getattr(m, k)[:] = v
        _refresh(m)


# light tip pads (sensitivity): the pad slide's inertia 2 g + 1 g armature (was + 30 g), damping 2 N s/m (was 14), the
# pulp limit refitted to the same Wu 2003 law at that inertia (tools/pad_probe.fit_pulp(0.2, 2.5, w_mass=0.003))
def _tip_light() -> dict:
    from hoigenbench.sim.contact_model import TIP_LIGHT_V3 as T
    return {"armature": T["armature"], "damping": T["damping"], "solref": list(T["slide_solref"]),
            "solimp": list(T["slide_solimp"])}


TIP_LIGHT = _tip_light()


# =====================================================================================================================
# sweeps
# =====================================================================================================================
TAP_VARIANTS = {
    "base": None,
    "fa05": {"finger_armature": 0.5},
    "fa0": {"finger_armature": "zero"},
    "light": {"tip_pad": TIP_LIGHT},
    "light_fa05": {"tip_pad": TIP_LIGHT, "finger_armature": 0.5},
    "light_fa0": {"tip_pad": TIP_LIGHT, "finger_armature": "zero"},
    "fa025": {"finger_armature": 0.25},
    "light_fa025": {"tip_pad": TIP_LIGHT, "finger_armature": 0.25},
    "rule": {"armature_rule": True},
    "light_rule": {"tip_pad": TIP_LIGHT, "armature_rule": True},
    "imp1": {"impratio": 1.0},
    "hs8": {"hand_solref": [0.008, 1.0]},
    "hs12": {"hand_solref": [0.012, 1.0]},
}


def _strip(r: dict, keep_series: bool) -> dict:
    s = r.pop("_series", None)
    if keep_series and s:
        n = int(round(0.06 / (r["dt_ms"] * 1e-3)))
        r["series"] = {k: [round(x, 6) for x in v[:n]] for k, v in s.items()}
    return r


def sweep_taps(surface: str, v0s=(0.5,), dts=DTS, variants=("base",), yaws=(0.0,), tag: str = "",
               var_dts: dict | None = None) -> dict:
    """Tap sweeps on one surface: per yaw (objects), variant, v0 and dt."""
    t0 = time.perf_counter()
    rig, info = tap_rig(surface)
    out = {"surface": surface, "pose": info, "runs": [], "t_pose_s": time.perf_counter() - t0}
    pose = (rig.d.qpos.copy(), rig.d.ctrl.copy())         # every launch from the same posed state
    for yaw in (yaws if surface != "table" else (0.0,)):
        rig.reset(qpos=pose[0], qvel=np.zeros(rig.m.nv), ctrl=pose[1])
        L = tap_launch(rig, surface, yaw_deg=yaw)
        out.setdefault("launch", []).append({"yaw_deg": yaw, **{k: v for k, v in L.items() if k.endswith(("deg", "rad"))}})
        for var in variants:
            for v0 in v0s:
                for dt in (var_dts or {}).get(var, dts):
                    try:
                        r = run_tap(rig, L, surface, v0, dt, mods=TAP_VARIANTS[var])
                    except Exception as e:           # noqa: BLE001  (a variant that blows up is a result)
                        r = {"dt_ms": dt * 1e3, "error": f"{type(e).__name__}: {e}"}
                    r.update({"variant": var, "yaw_deg": yaw, "v0_m_s": v0})
                    out["runs"].append(_strip(r, keep_series=var in ("base", "light_fa05")))
                    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                      if k in ("variant", "yaw_deg", "v0_m_s", "dt_ms", "peak_raw_N", "peak_fir500_N",
                                               "peak_first5ms_N", "t_peak_ms", "impulse_Ns", "pen_max_mm",
                                               "pad_comp_max_mm", "obj_disp_max_mm", "finite", "error")}), flush=True)
    write(f"tap_{surface}{tag}", out)
    return out


# ---- drops: tools/skin_study.py's probe (0.2 kg sphere r 20 mm, held laterally by slide springs) ---------------------
def _skin_study():
    sys.path.insert(0, str(REPO / "tools"))
    import skin_study
    return skin_study


def drop_scene(kind: str = "ball"):
    return _skin_study().build(kind)


def run_drop(scene, region: str, dt: float, kind: str = "ball", height: float = 0.10, T: float = 0.4) -> dict:
    """skin_study.drop's protocol (probe released `height` above the region's surface) at step dt, recording the
    per-step force series."""
    SS = _skin_study()
    from hoigenbench.sim.env import physics_step
    sc, m, d, (q0, v0, c0) = scene
    m.opt.timestep = dt
    try:
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
        mujoco.mj_forward(m, d)
        pb = m.body("probe").id
        x = SS._point(m, d, region)
        gid = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(m, d, np.array([x[0], x[1], x[2] + 0.5]), np.array([0, 0, -1.0]), None, 1, pb, gid)
        z_surf = x[2] + 0.5 - dist
        half = SS.PROBES[kind]["size"][1] if SS.PROBES[kind]["type"] == "cylinder" else SS.PROBES[kind]["size"][0]
        ja = [m.joint(f"probe_{c}").id for c in "xyz"]
        qa = [m.jnt_qposadr[j] for j in ja]
        for q_, v_, b_ in zip(qa, (x[0], x[1], z_surf + height + half), SS.BASE):
            d.qpos[q_] = v_ - b_
        m.qpos_spring[qa[0]], m.qpos_spring[qa[1]] = x[0] - SS.BASE[0], x[1] - SS.BASE[1]
        d.eq_active[m.equality("probe_hold").id] = 0
        mujoco.mj_forward(m, d)
        want = SS.REGIONS[region][0]
        GA = np.zeros(m.ngeom, bool)
        GA[m.geom_bodyid == pb] = True
        if want == "table":
            GB = geom_mask_entity(sc, ["table"])
        else:
            GB = geom_mask_bodies(m, ["Hips"])
        dz = int(m.jnt_dofadr[ja[2]])
        # free fall to 1 mm above: skip ahead analytically (identical start velocity for every dt)
        v_in = math.sqrt(2 * 9.81 * (height - 0.001))
        d.qpos[qa[2]] -= height - 0.001
        d.qvel[dz] = -v_in
        mujoco.mj_forward(m, d)
        n = int(round(T / dt))
        rec = np.zeros((n, 4))
        z0 = float(d.xpos[pb][2])
        for k in range(n):
            physics_step(m, d, sc.root_dof, (), 1)
            F, pen, _ = geom_contact_sum(m, d, GA, GB)
            rec[k] = (d.time, F, pen, float(d.xpos[pb][2]))
        t, F, pen, z = rec.T
        res = series_metrics(t - t[0] + dt, F, pen, dt, window=0.15)
        on = np.nonzero(F > 1e-6)[0]
        i0 = int(on[0]) if len(on) else 0
        res.update({"event": f"drop_{region}", "probe": kind, "v_in_m_s": v_in, "finite": finite(m, d),
                    "rebound_mm": float((z[i0:].max() - z[i0]) * 1e3) if len(on) else 0.0,
                    "rest_pen_mm": float(pen[-int(0.05 / dt):].mean() * 1e3)})
        res["_series"] = {"t": (t - t[0] + dt).tolist(), "F": F.tolist(), "pen": pen.tolist()}
        return res
    finally:
        m.opt.timestep = 0.002


# ---- setting an object down: the free cup / bottle landing upright on the table -----------------------------------
def run_setdown(rig, obj: str, v: float, dt: float, T: float = 0.25) -> dict:
    m, d = rig.m, rig.d
    m.opt.timestep = dt
    try:
        rig.reset()
        b, jq, jv = _object_free(rig, obj)
        d.qpos[jq + 2] += 0.001
        d.qvel[jv:jv + 6] = 0
        d.qvel[jv + 2] = -v
        mujoco.mj_forward(m, d)
        GA = geom_mask_bodies(m, [obj])
        GB = geom_mask_entity(rig.sc, ["table"])
        n = int(round(T / dt))
        rec = np.zeros((n, 4))
        for k in range(n):
            rig.step(1)
            F, pen, _ = geom_contact_sum(m, d, GA, GB)
            rec[k] = (d.time, F, pen, float(d.xpos[b][2]))
        t, F, pen, z = rec.T
        res = series_metrics(t - t[0] + dt, F, pen, dt, window=0.1)
        on = np.nonzero(F > 1e-6)[0]
        i0 = int(on[0]) if len(on) else 0
        res.update({"event": f"setdown_{obj}", "v_in_m_s": v, "mass_kg": float(m.body_subtreemass[b]),
                    "rebound_mm": float((z[i0:].max() - z[i0]) * 1e3), "finite": finite(m, d),
                    "rest_F_N": float(F[-int(0.03 / dt):].mean())})
        res["_series"] = {"t": (t - t[0] + dt).tolist(), "F": F.tolist(), "pen": pen.tolist()}
        return res
    finally:
        m.opt.timestep = 0.002


# ---- the hand landing on the table / the thigh ----------------------------------------------------------------------
ARM_COAST = ["R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex", "R_forearm_pron", "R_wrist_flex",
             "R_wrist_dev"]
FLAT = {f"R_{f}_{j}": v for f in ("index", "middle", "ring", "little") for j, v in (("mcp_flex", 10.0), ("curl", 20.0))}


def land_rig(target: str):
    """Right hand palm down, fingers nearly straight: over the table (target "table": ~15 mm over the top) or lifted
    ~40 mm off its resting place on the right thigh (target "thigh")."""
    from hoigenbench.validation.functional import Rig
    from hoigenbench.validation import functional_support as FS
    rig = Rig("smplx_v3")
    rig.reset()
    if target == "table":
        handg = _colliding(rig.m, np.nonzero(geom_mask_bodies(rig.m, ["RightHand"]))[0])
        tg = rig.entity_geoms(["table"])
        rig.move({**FS.OVERHEAD, "R_shoulder_abd": 40.0}, 1.5, hold=0.3)
        rig.move({"R_shoulder_flex": 80.0, "R_elbow_flex": 30.0, "R_forearm_pron": 85.0, "R_wrist_flex": 0.0, **FLAT},
                 1.0, hold=0.3)
        for flex in np.arange(80.0, 5.0, -0.5):
            if min_dist(rig.m, rig.d, handg, tg, 0.2) <= 0.03:
                break
            rig.move({"R_shoulder_flex": float(flex)}, 0.04)
        rig.run(0.5)
    else:
        handg = _colliding(rig.m, np.nonzero(geom_mask_bodies(rig.m, ["RightHand"]))[0])
        tg = _colliding(rig.m, np.nonzero(geom_mask_bodies(rig.m, ["RightLeg"]))[0])
        rig.move({"R_shoulder_flex": rig.target("R_shoulder_flex") + 8.0}, 0.6, hold=0.6)
    return rig, handg, tg


def launch_joint(rig, joint: str, ga, gb, sign: float, gap0: float = 0.001):
    """The angle of `joint` (moved in direction `sign`, others frozen) at which ga is gap0 from gb, and the closing
    lever dgap/dq there (m/rad)."""
    m, d = rig.m, rig.d
    qa = int(rig.sc.joint_qadr[rig.jidx[joint]])
    q0 = float(d.qpos[qa])

    def gap(a):
        d.qpos[qa] = a
        mujoco.mj_kinematics(m, d)
        return min_dist(m, d, ga, gb, 0.3)
    lo = hi = None
    prev = q0
    for k in range(1, 81):                      # the first crossing, in 0.5 deg steps (a limb can pass through)
        a = q0 + sign * math.radians(0.5 * k)
        if gap(a) <= gap0:
            lo, hi = prev, a
            break
        prev = a
    if lo is None:
        raise RuntimeError(f"{joint}: no contact within 40 deg")
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) > gap0 else (lo, mid)
    a1 = 0.5 * (lo + hi)
    h = 1e-4
    lever = abs(gap(a1 - h) - gap(a1 + h)) / (2 * h)
    d.qpos[qa] = a1
    mujoco.mj_forward(m, d)
    return {"q_launch_deg": math.degrees(a1), "q_start_deg": math.degrees(q0), "lever_m_per_rad": lever,
            "sign": sign, "qpos": d.qpos.copy(), "ctrl": d.ctrl.copy()}


def run_land(rig, L: dict, handg, tg, target: str, v: float, dt: float, T: float = 0.2, coast_T: float = 0.08) -> dict:
    m, d = rig.m, rig.d
    m.opt.timestep = dt
    try:
        rig.reset(qpos=L["qpos"], qvel=np.zeros(m.nv), ctrl=L["ctrl"])
        da = int(rig.sc.joint_dadr[rig.jidx["R_shoulder_flex"]])
        d.qvel[da] = L["sign"] * v / L["lever_m_per_rad"]
        mujoco.mj_forward(m, d)
        coast = Coast(rig, ARM_COAST)
        GA = np.zeros(m.ngeom, bool)
        GA[handg] = True
        GA |= geom_mask_bodies(m, ["RightHand"])
        GB = np.zeros(m.ngeom, bool)
        GB[tg] = True
        n = int(round(T / dt))
        rec = np.zeros((n, 3))
        hold = None
        for k in range(n):
            if k * dt < coast_T:
                coast.apply(d)
            elif hold is None:
                rig.hold_here(("R_",))
                hold = True
            rig.step(1)
            F, pen, _ = geom_contact_sum(m, d, GA, GB)
            rec[k] = (d.time, F, pen)
        t, F, pen = rec.T
        res = series_metrics(t - t[0] + dt, F, pen, dt, window=0.08)
        res.update({"event": f"land_{target}", "v_in_m_s": v, "finite": finite(m, d)})
        res["_series"] = {"t": (t - t[0] + dt).tolist(), "F": F.tolist(), "pen": pen.tolist()}
        return res
    finally:
        m.opt.timestep = 0.002


def _show(r: dict) -> None:
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                      if k in ("event", "v_in_m_s", "dt_ms", "peak_raw_N", "peak_fir500_N", "peak_bw200_N", "t_peak_ms",
                               "impulse_Ns", "duration_ms", "pen_max_mm", "separations", "rebound_mm", "finite",
                               "error")}), flush=True)


def sweep_events(kinds=("drop", "setdown", "land"), dts=DTS, tag: str = "") -> dict:
    out = {"runs": []}

    def add(r):
        _show(r)
        out["runs"].append(_strip(r, keep_series=True))
    if "drop" in kinds:
        sc = drop_scene("ball")
        for region in ("forearm", "thigh", "back_of_hand", "table"):
            for dt in dts:
                try:
                    add(run_drop(sc, region, dt))
                except Exception as e:                 # noqa: BLE001
                    add({"event": f"drop_{region}", "dt_ms": dt * 1e3, "error": f"{type(e).__name__}: {e}"})
    if "setdown" in kinds:
        from hoigenbench.validation.functional import Rig
        rig = Rig("smplx_v3", objects=("cup", "bottle"))
        for obj in ("cup", "bottle"):
            for v in (0.2, 0.5):
                for dt in dts:
                    add(run_setdown(rig, obj, v, dt))
    if "land" in kinds:
        for target in ("table", "thigh"):
            rig, hg, tg = land_rig(target)
            L = launch_joint(rig, "R_shoulder_flex", hg, tg, -1.0)
            out.setdefault("launch", {})[target] = {k: v for k, v in L.items() if k not in ("qpos", "ctrl")}
            for dt in dts:
                add(run_land(rig, L, hg, tg, target, 0.5, dt))
    write(f"events{tag}", out)
    return out


# =====================================================================================================================
# cost
# =====================================================================================================================
def cost(dt: float, water: bool = True, seconds: float = 6.0, wiggle: bool = True) -> dict:
    """drink_water (SMPL-X neutral, preset v3) through Env at step dt: wall time per physics step and per simulated
    second over `seconds` (after reset), holding the initial targets with a slow arm wiggle (both shoulders +-6 deg at
    0.5 Hz, so contacts change as in a run) -> the 120 s episode's physics wall time."""
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    ov = {"episode": {"sim_dt": float(dt)}}
    if not water:
        ov = no_water_overrides(task, ov)
    t0 = time.perf_counter()
    env = Env(task, overrides=ov)
    obs = env.reset()
    t_build = time.perf_counter() - t0
    names = env.info["actuator_names"]
    tg0 = np.asarray(env.info["init_targets"], float).copy()
    ia = [names.index(n) for n in ("R_shoulder_flex", "L_shoulder_flex") if n in names]
    n = int(round(seconds * env.control_hz))
    it = []
    t0 = time.perf_counter()
    for k in range(n):
        tg = tg0.copy()
        if wiggle:
            tg[ia] += math.radians(6.0) * math.sin(2 * math.pi * 0.5 * k / env.control_hz)
        env.step(tg)
        it.append(int(env.data.solver_niter[0]))
    wall = time.perf_counter() - t0
    steps = env._step_at
    return {"dt_ms": dt * 1e3, "water": water, "n_particles": env.info["n_particles"], "sim_s": seconds,
            "physics_steps": steps, "ms_per_step": 1e3 * wall / steps, "wall_per_sim_s": wall / seconds,
            "episode_120s_wall_min": 120.0 * wall / seconds / 60.0, "rtf": seconds / wall,
            "cg_iter_mean": float(np.mean(it)), "build_reset_s": t_build}


# =====================================================================================================================
# static calibrations at another step (refsafe changes no solref of the model: the audit; these check the rest)
# =====================================================================================================================
SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}


def _contact_study(dt: float):
    import importlib
    os.environ["W3_SUBJECT"] = "smplx/v1_1/neutral"
    sys.path.insert(0, str(REPO / "tools"))
    import contact_study as cs
    cs = importlib.reload(cs)
    cs.DT = dt
    from hoigenbench.sim import hand as H
    H.SCENE_OPTION = H.SCENE_OPTION.replace('timestep="0.002"', f'timestep="{dt:g}"') if dt != 0.002 else H.SCENE_OPTION
    return cs


def calib_pad(dt: float) -> dict:
    """tools/pad_probe.py's press of the SMPL-X index tip pad (plate rig, ring9) at step dt: compression per force."""
    cs = _contact_study(dt)
    rows = []
    for F in (0.25, 0.5, 1.0, 2.0, 4.0, 7.0, 10.0, 20.0):
        r = cs.press_slip_twist("ring9", "v3", None, F, target="plane", obj="neutral", do_slip=False, do_twist=False)
        rows.append({"F": F, "compression_mm": r.get("compression_mm"), "r_eff_mm": r["r_eff_mm"], "points": r["points"],
                     "force_N": r["force"]})
    return {"dt_ms": dt * 1e3, "rows": rows}


def calib_hold(dt: float, mass: float = 0.4) -> dict:
    """contact_study's power hold (SMPL-X hand, capsule colliders, dynamic pads, noslip 10): 10 s slip at step dt."""
    cs = _contact_study(dt)
    r = cs.hand_power_hold("v3_caps", noslip=10, mass=mass)
    r.pop("trace", None)
    return {"dt_ms": dt * 1e3, **{k: v for k, v in r.items() if not isinstance(v, dict)}}


def calib_seat(dt: float) -> dict:
    from hoigenbench.validation import seat_load
    with scene_dt(dt):
        r = seat_load.measure(SMPLX, 3.0)
    return {"dt_ms": dt * 1e3, **r}


def calib_rest(dt: float) -> dict:
    """The functional suite's rest protocols (raw ctrl Rig, as functional_support runs them) at step dt."""
    from hoigenbench.validation.functional import Rig
    from hoigenbench.validation import functional_support as FS
    out = {"dt_ms": dt * 1e3}
    for name, fn in (("palm_on_table", FS.palm_on_table), ("forearm_on_table", FS.forearm_on_table),
                     ("hands_on_thighs", FS.hands_on_thighs)):
        rig = Rig("smplx_v3", extra={"episode": {"sim_dt": dt}})
        try:
            out[name] = fn(rig)
        except Exception as e:                       # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def _limit_excess(rig, joints) -> dict:
    m, d = rig.m, rig.d
    worst, by = 0.0, {}
    for j in joints:
        jid = m.joint(j).id
        if not m.jnt_limited[jid]:
            continue
        q = float(d.qpos[m.jnt_qposadr[jid]])
        lo, hi = m.jnt_range[jid]
        e = math.degrees(max(0.0, q - hi, lo - q))
        by[j] = e
        worst = max(worst, e)
    return {"worst_deg": worst, "top": dict(sorted(by.items(), key=lambda kv: -kv[1])[:5])}


def calib_fist(dt: float) -> dict:
    """validation.dynamics' full-effort fist (every right-hand flexor at its cap) and its 3 s quiet hold of the scene,
    at step dt: finite, internal force, settled jitter, the worst finger joint past its limit."""
    from hoigenbench.validation import dynamics as DY
    with scene_dt(dt):
        rig = DY.Rig(SMPLX, {"preset": "v3"})
    joints = [j for j in rig.sc.joint_names if j.startswith("R_") and any(f in j for f in ("thumb", "index", "middle",
                                                                                           "ring", "little"))]
    f = DY.stress_fist(rig)
    lim = _limit_excess(rig, joints)
    q = DY.quiet_hold(rig, 3.0)
    return {"dt_ms": dt * 1e3, "fist": f, "fist_limit_excess": lim, "quiet_hold": q}


CALIB = {"pad": calib_pad, "hold": calib_hold, "seat": calib_seat, "rest": calib_rest, "fist": calib_fist}


# =====================================================================================================================
# summary
# =====================================================================================================================
JINDRICH = {"source": "Jindrich, Zhou, Becker & Dennerlein 2003, J Biomech 36:497-503, Table 1 (8 adults, index taps on a "
                      "stiff load cell, 10 kHz, 20th-order Hamming FIR at 500 Hz)",
            "relaxed_normal": {"v_m_s": (0.75, 0.27), "peak_N": (2.32, 1.14), "t_peak_ms": (3.7, 0.7), "ds_mm": (1.74, 0.58)},
            "relaxed_fast": {"v_m_s": (0.91, 0.28), "peak_N": (3.25, 1.31), "t_peak_ms": (3.4, 0.6), "ds_mm": (2.00, 0.62)},
            "cocontracted_normal": {"v_m_s": (0.66, 0.25), "peak_N": (1.90, 0.81), "t_peak_ms": (4.2, 1.6)},
            "cocontracted_fast": {"v_m_s": (0.80, 0.25), "peak_N": (2.99, 1.80), "t_peak_ms": (3.8, 0.6)},
            "verified": "read from the paper's PDF (CDC stacks 214532), 2026-11-13"}
KEYS = ("peak_raw_N", "peak_fir500_N", "impulse_Ns", "impulse_10ms_Ns", "duration_ms", "pen_max_mm")


def _load(name):
    p = OUT / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _by_dt(runs, **match):
    out = {}
    for r in runs or []:
        if "error" in r or any(r.get(k) != v for k, v in match.items()):
            continue
        if "impulse_10ms_Ns" not in r and r.get("series"):         # runs from before the field: from the stored series
            F = np.asarray(r["series"]["F"], float)
            on = np.nonzero(F > 1e-6)[0]
            dt = r["dt_ms"] * 1e-3
            if len(on):
                r["impulse_10ms_Ns"] = float(F[on[0]:on[0] + max(1, int(round(0.010 / dt)))].sum() * dt)
        out[round(r["dt_ms"], 3)] = r
    return out


def cup_regression() -> dict:
    """cup_of_water wrap runs under OUT/cup_dt*: per folder, per seed success / lift / slip / spill / grip / closure peak /
    real-time factor."""
    out = {}
    for d in sorted(OUT.glob("cup_dt*")):
        rows = []
        for f in sorted(d.glob("v3p_ns10_wrap/*/metrics.json")):
            m = json.loads(f.read_text())
            g, sl, t = m.get("grip", {}), m.get("slip", {}), m.get("timing", {})
            rows.append({"seed": m["seed"], "success": m["success"], "lift_mm": m.get("criteria", {}).get("lift_mm"),
                         "slip_hold_carry_mm": sl.get("hold_and_carry", {}).get("max_mm"),
                         "spilled_end": m.get("water", {}).get("spilled_end"), "grip_N": g.get("total_N_mean"),
                         "grip_over_slip_limit": g.get("grip_over_slip_limit"),
                         "closure_peak_N": (g.get("closure_peak_N") or {}).get("total"),
                         "joint_limit_excess_deg": m.get("self_and_limits", {}).get("joint_limit_excess_deg"),
                         "rtf_physics": t.get("rtf_physics"), "wall_s": t.get("wall_s"), "audit_ok": m.get("audit", {}).get("ok")})
        out[d.name] = {"n": len(rows), "success": sum(bool(r["success"]) for r in rows), "runs": rows}
    return out


def summary() -> dict:
    rows = []

    def add(event, ref, quality, g, note=""):
        if not g:
            return
        rows.append({"event": event, "reference": ref, "ref_quality": quality, "note": note,
                     "by_dt": {str(dt): {k: g[dt].get(k) for k in KEYS} for dt in sorted(g, reverse=True)}})
    tt = (_load("tap_table") or {}).get("runs")
    for v0, ref in ((0.5, "~1.5 N (Jindrich's 2.32 N at 0.75 m/s scaled with v; derived)"),
                    (0.75, "2.32 +- 1.14 N, filtered 500 Hz, t_peak 3.7 ms (Jindrich 2003, relaxed normal-speed)")):
        add(f"fingertip tap, rigid table, {v0} m/s", ref, "primary human data (n = 8; rigid load cell)" if v0 == 0.75
            else "derived", _by_dt(tt, variant="base", v0_m_s=v0))
    for var, lab in (("fa0", "finger armature 0"), ("light_fa0", "light pad + finger armature 0")):
        add(f"fingertip tap, rigid table, 0.75 m/s ({lab}; sensitivity)", "as above", "primary", _by_dt(tt, variant=var, v0_m_s=0.75))
    tr = (_load("tap_table_rule") or {}).get("runs")
    add("fingertip tap, rigid table, 0.75 m/s (armature rule at the run's dt)", "as above", "primary",
        _by_dt(tr, variant="rule", v0_m_s=0.75))
    cy = (_load("tap_cup_yaws") or {}).get("runs") or []
    _by_dt(cy)                                         # fills impulse_10ms_Ns from the stored series
    if cy:
        g = {}
        for dt in sorted({round(r["dt_ms"], 3) for r in cy if "error" not in r}, reverse=True):
            rs = [r for r in cy if "error" not in r and r["variant"] == "base" and round(r["dt_ms"], 3) == dt]
            g[dt] = {k: float(np.median([r[k] for r in rs])) for k in KEYS if all(k in r for r in rs)}
            g[dt]["worst_peak_fir500_N"] = float(max(r["peak_fir500_N"] for r in rs))
        rows.append({"event": "fingertip tap, free cup (0.2 kg) side wall, 0.5 m/s, median of 9 contact points",
                     "reference": "none for a free glass; dt 0.2 ms = numerical reference", "ref_quality": "numerical",
                     "by_dt": {str(k): v for k, v in g.items()}})
    for name, lab in (("tap_bottle_yaws", "free bottle (0.28 kg, 16-sided box prism) side wall, 0.5 m/s, median of 6"),):
        by = (_load(name) or {}).get("runs") or []
        _by_dt(by)
        if by:
            g = {}
            for dt in sorted({round(r["dt_ms"], 3) for r in by if "error" not in r}, reverse=True):
                rs = [r for r in by if "error" not in r and r["v0_m_s"] == 0.5 and round(r["dt_ms"], 3) == dt]
                g[dt] = {k: float(np.median([r[k] for r in rs])) for k in KEYS if all(k in r for r in rs)}
                g[dt]["worst_peak_fir500_N"] = float(max(r["peak_fir500_N"] for r in rs))
            rows.append({"event": f"fingertip tap, {lab}", "reference": "numerical", "ref_quality": "numerical",
                         "by_dt": {str(k): v for k, v in g.items()}})
    tc = (_load("tap_cyl") or {}).get("runs")
    for v0 in (0.2, 0.5, 0.75):
        add(f"fingertip tap, smooth free cylinder (the cup's size and mass), {v0} m/s", "numerical", "numerical",
            _by_dt(tc, variant="base", v0_m_s=v0))
    cd = (_load("tap_cup_diag") or {}).get("runs")
    for v0 in (0.1, 0.2):
        add(f"fingertip tap, free cup, {v0} m/s (contact point 0)", "numerical", "numerical",
            _by_dt(cd, variant="base", v0_m_s=v0, yaw_deg=0.0))
    ev = (_load("events") or {}).get("runs") or []
    evl = (_load("events_land") or {}).get("runs") or []
    for e, ref in (("drop_forearm", "no measured drop; linear-tissue estimate 15-35 N (derived)"),
                   ("drop_thigh", "as above"), ("drop_back_of_hand", "none"), ("drop_table", "none")):
        add(f"0.2 kg ball dropped 10 cm: {e[5:]}", ref, "none / derived", _by_dt(ev, event=e))
    for obj in ("cup", "bottle"):
        for v in (0.2, 0.5):
            add(f"{obj} set down on the table at {v} m/s (free, upright)", "none", "numerical",
                _by_dt(ev, event=f"setdown_{obj}", v_in_m_s=v))
    for tg in ("table", "thigh"):
        add(f"hand (palm down) landing on the {tg} at 0.5 m/s, arm coasting", "none", "numerical", _by_dt(evl, event=f"land_{tg}"))
    res = {"jindrich": JINDRICH, "rows": rows, "cost": _load("cost"),
           "calib": {k: _load(f"calib_dt{k}ms") for k in ("2", "1", "0.5")},
           "cup_regression": cup_regression(), "segments": {k: _load(k) for k in ("segment_dt0.5ms", "segment_dt0.5ms_water")}}
    write("summary", res)
    md = ["| event | dt 2 ms | dt 1 ms | dt 0.5 ms | dt 0.2 ms (ref) | reference (quality) |", "|---|---|---|---|---|---|"]
    for r in rows:
        cells = []
        for dt in ("2.0", "1.0", "0.5", "0.2"):
            x = r["by_dt"].get(dt)
            imp = (x.get("impulse_10ms_Ns") if x.get("impulse_10ms_Ns") is not None else x["impulse_Ns"]) if x else 0
            cells.append("-" if not x else f"{x['peak_raw_N']:.1f} / {x['peak_fir500_N']:.1f} N, {imp:.3f} N s, "
                                           f"{x['pen_max_mm']:.2f} mm")
        md.append(f"| {r['event']} | " + " | ".join(cells) + f" | {r['reference']} ({r['ref_quality']}) |")
    (OUT / "summary.md").write_text("Cells: raw per-step peak / 500 Hz-filtered peak, impulse of the first 10 ms of contact, "
                                    "max raw penetration.\n\n" + "\n".join(md) + "\n")
    return res


# =====================================================================================================================
# regression helpers at another step
# =====================================================================================================================
def segment(dt: float, seconds: float = 2.0, water: bool = False, repeat: int = 2) -> dict:
    """drink_water's scene built at step dt (through Env, the real build path), reset, `seconds` of the cost wiggle;
    repeated with a fresh Env: finite, no MuJoCo warnings, and bit-identical final states (determinism)."""
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    ov = {"episode": {"sim_dt": float(dt)}}
    if not water:
        ov = no_water_overrides(task, ov)
    finals, out = [], {"dt_ms": dt * 1e3, "water": water, "seconds": seconds}
    for r in range(repeat):
        env = Env(task, overrides=ov)
        env.reset()
        names = env.info["actuator_names"]
        tg0 = np.asarray(env.info["init_targets"], float).copy()
        ia = [names.index(n) for n in ("R_shoulder_flex", "L_shoulder_flex") if n in names]
        n = int(round(seconds * env.control_hz))
        for k in range(n):
            tg = tg0.copy()
            tg[ia] += math.radians(6.0) * math.sin(2 * math.pi * 0.5 * k / env.control_hz)
            env.step(tg)
        out[f"run{r}"] = {"finite": finite(env.model, env.data), "time": float(env.data.time),
                          "warnings": {mujoco.mjtWarning(i).name: int(env.data.warning[i].number)
                                       for i in range(len(env.data.warning)) if int(env.data.warning[i].number)},
                          "timestep": float(env.model.opt.timestep), "steps": env._step_at}
        finals.append((env.data.qpos.copy(), env.data.qvel.copy()))
    out["bit_identical"] = all(np.array_equal(finals[0][0], f[0]) and np.array_equal(finals[0][1], f[1]) for f in finals[1:])
    return out


def functional_at(dt: float, groups=("support", "contact")) -> dict:
    """The functional suite's groups (validation.functional.run_group, SMPL-X preset v3) with every scene built at step
    dt; results in OUT / functional_dt<dt>ms (the suite's own files are not touched)."""
    from hoigenbench.validation import functional as FN
    od = OUT / f"functional_dt{dt * 1e3:g}ms"
    od.mkdir(parents=True, exist_ok=True)
    res = {}
    with scene_dt(dt):
        for g in groups:
            t0 = time.perf_counter()
            res[g] = FN.run_group(g, "smplx_v3", out_dir=od)
            print(g, "done", round(time.perf_counter() - t0, 1), "s", flush=True)
    return res


def jam_normals(cases=((4.0, 0.0002), (4.0, 0.002), (6.0, 0.002), (6.0, 0.0002)), v0: float = 0.5) -> list[dict]:
    """The cup tap's contacts at its peak step: per pad-sphere x wall-box contact, its force, depth and |n . radial|
    (1 = the wall's outward normal; less = a box edge where two wall boxes meet)."""
    rig, info = tap_rig("cup")
    pose = (rig.d.qpos.copy(), rig.d.ctrl.copy())
    m, d = rig.m, rig.d
    cupb = m.body("cup").id
    out = []
    for yaw, dt in cases:
        rig.reset(qpos=pose[0], qvel=np.zeros(m.nv), ctrl=pose[1])
        L = tap_launch(rig, "cup", yaw_deg=yaw)
        m.opt.timestep = dt
        try:
            rig.reset(qpos=L["qpos"], qvel=np.zeros(m.nv), ctrl=L["ctrl"])
            da = int(rig.sc.joint_dadr[rig.jidx["R_index_mcp_flex"]])
            d.qvel[da] = v0 / L["lever_m_per_rad"]
            mujoco.mj_forward(m, d)
            coast = Coast(rig, ["R_index_mcp_flex"])
            best = (0.0, [], 0.0)
            for k in range(int(round(0.04 / dt))):
                coast.apply(d)
                rig.step(1)
                rows, F = [], 0.0
                for c in d.contact[:d.ncon]:
                    b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                    if cupb in (b1, b2) and "Index" in (m.body(b1).name + m.body(b2).name):
                        f = float(d.efc_force[c.efc_address]) if c.efc_address >= 0 else 0.0
                        n = np.array(c.frame[:3])
                        rr = c.pos - d.xpos[cupb]
                        rr[2] = 0.0
                        rr /= max(np.linalg.norm(rr), 1e-12)
                        rows.append({"pad": m.geom(c.geom1).name, "wall": m.geom(c.geom2).name, "F_N": f,
                                     "depth_mm": -float(c.dist) * 1e3, "n_dot_radial": abs(float(n @ rr))})
                        F += f
                if F > best[0]:
                    best = (F, rows, (k + 1) * dt * 1e3)
        finally:
            m.opt.timestep = 0.002
        out.append({"yaw_deg": yaw, "dt_ms": dt * 1e3, "peak_N": best[0], "t_ms": best[2],
                    "contacts": sorted(best[1], key=lambda r: -r["F_N"])[:8]})
        print(json.dumps({k: v for k, v in out[-1].items() if k != "contacts"}),
              [(r["F_N"].__round__(1), r["n_dot_radial"].__round__(2)) for r in out[-1]["contacts"][:4]], flush=True)
    write("jam_normals", {"runs": out})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hoigenbench.validation.impacts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tap")
    t.add_argument("surface", choices=("table", "cup", "bottle", "cyl"))
    t.add_argument("--v0", default="0.5")
    t.add_argument("--dts", default="2,1,0.5,0.2", help="ms")
    t.add_argument("--variants", default="base")
    t.add_argument("--yaws", default="0")
    t.add_argument("--tag", default="")
    sub.add_parser("audit")
    sub.add_parser("jam")
    sg = sub.add_parser("segment")
    sg.add_argument("--dt", type=float, default=0.5, help="ms")
    sg.add_argument("--seconds", type=float, default=2.0)
    sg.add_argument("--water", action="store_true")
    fu = sub.add_parser("functional")
    fu.add_argument("--dt", type=float, default=0.5, help="ms")
    fu.add_argument("--groups", default="support,contact")
    sub.add_parser("summary")
    rc = sub.add_parser("cup", help="cup_of_water's unassisted wrap (preset v3, noslip 10, SMPL-X) at another step")
    rc.add_argument("--dt", type=float, default=0.5, help="ms")
    rc.add_argument("--seed", type=int, default=0)
    rc.add_argument("--video", action="store_true")
    rc.add_argument("--light-tips", action="store_true", help="contact_model.LIGHT_TIPS on")
    k = sub.add_parser("calib")
    k.add_argument("--dt", type=float, default=1.0, help="ms")
    k.add_argument("--parts", default="pad,hold,seat,rest,fist")
    k.add_argument("--light-tips", action="store_true", help="contact_model.LIGHT_TIPS on")
    c = sub.add_parser("cost")
    c.add_argument("--dts", default="2,1")
    c.add_argument("--seconds", type=float, default=6.0)
    c.add_argument("--no-water", action="store_true")
    c.add_argument("--tag", default="")
    e = sub.add_parser("events")
    e.add_argument("--kinds", default="drop,setdown,land")
    e.add_argument("--dts", default="2,1,0.5,0.2")
    e.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    fl = lambda s: tuple(float(x) for x in s.split(","))
    if a.cmd == "tap":
        sweep_taps(a.surface, fl(a.v0), tuple(x * 1e-3 for x in fl(a.dts)), tuple(a.variants.split(",")), fl(a.yaws), a.tag)
    elif a.cmd == "events":
        sweep_events(tuple(a.kinds.split(",")), tuple(x * 1e-3 for x in fl(a.dts)), a.tag)
    elif a.cmd == "cost":
        res = []
        for dt in fl(a.dts):
            r = cost(dt * 1e-3, water=not a.no_water, seconds=a.seconds)
            print(json.dumps(r), flush=True)
            res.append(r)
        write(f"cost{a.tag}", {"runs": res})
    elif a.cmd == "calib":
        res = {}
        if a.light_tips:
            from hoigenbench.sim import contact_model as CM
            CM.LIGHT_TIPS = True
        for part in a.parts.split(","):
            t1 = time.perf_counter()
            try:
                res[part] = CALIB[part](a.dt * 1e-3)
            except Exception as e:                    # noqa: BLE001
                import traceback
                res[part] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]}
            res[part]["wall_s"] = time.perf_counter() - t1
            print(part, json.dumps(res[part], default=_json_default)[:600], flush=True)
            write(f"calib_dt{a.dt:g}ms" + ("_lighttips" if a.light_tips else ""), res)
    elif a.cmd == "cup":
        from hoigenbench.validation import cup_of_water as CW
        if a.light_tips:
            from hoigenbench.sim import contact_model as CM
            CM.LIGHT_TIPS = True
        root = OUT / (f"cup_dt{a.dt:g}ms" + ("_lighttips" if a.light_tips else ""))
        argv2 = ["run", "--preset", "v3", "--subject", "smplx", "--seed", str(a.seed), "--grasp", "wrap", "--noslip", "10",
                 "--root", str(root), "--no-record"] + (["--video"] if a.video else [])
        with scene_dt(a.dt * 1e-3):
            CW.main(argv2)
    elif a.cmd == "summary":
        summary()
        print((OUT / "summary.md").read_text())
    elif a.cmd == "segment":
        r = segment(a.dt * 1e-3, a.seconds, a.water)
        print(json.dumps(r))
        write(f"segment_dt{a.dt:g}ms{'_water' if a.water else ''}", r)
    elif a.cmd == "functional":
        functional_at(a.dt * 1e-3, tuple(a.groups.split(",")))
    elif a.cmd == "jam":
        jam_normals()
    elif a.cmd == "audit":
        write("refsafe_audit", {"no_water": audit(water=False), "water": audit(water=True)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
