"""Cup-of-water grasp test: can the body hold and move a glass of water through contact friction alone?

The seated drink_water subject reaches for a glass tumbler filled to 75 % of its height with particle water (691
frictionless 3.5 mm spheres, 193 ml, 0.19 kg; glass 0.2 kg), closes a power grasp round it (palm, thumb and all four
fingers), lifts it 12 cm, holds it 3 s, carries it toward the mouth while turning it 40 deg about the vertical and
tilting it 25 deg toward the face as if about to drink, returns it upright, sets it down, lets go and withdraws.
Nothing helps: no assist (the drink_water glue: hoigenbench/sim/assist.py welds a held bottle to the palm), no weld /
equality / mocap on the glass or the hand, no invisible collider (drink_water's cup carries a hidden solid backing
cylinder, group 3: removed here, so the fingers press on the 3 mm glass wall itself). `audit()` lists every equality,
weld, mocap body, invisible collider, explicit contact pair, non-human exclude / gravity compensation / actuator,
runtime hook and the assist of the compiled model + Env and asserts that none involves the glass, its water or a hand.

Scene: tasks/drink_water/task.yaml (table, chair, physics CG 300 iterations) with an explicit subject (SUBJECTS:
"c000" = clinicians/v2/c000 on its 0.40 m seat, the 2026-11-12 runs; "smplx" = SMPL-X neutral on task.yaml's 0.41 m
seat; `--subject`) and body (VARIANTS, each naming its preset), with the bottle removed and the cup replaced by `water_cup` (registered here): cup.py's geometry (20 glass-wall boxes, floor
plate, six feet) made 20 mm taller (CUP_PARAMS: on the 80 mm cup the index and thumb tips ended over the opening)
minus the backing cylinder, plus the particles (particles.py, the bottle's water model) settled once by a standalone
simulation and cached under hoigenbench/validation/data/ (keyed like particles.settled_positions). Each particle
weighs the water it stands for (1000 kg/m^3 * v_p). The glass stands at CUP_XY (+-1 cm per seed).

Controller (`CupPolicy`): PD targets for the real actuators at 60 Hz, closed-loop on the observed state. One
task-space plan of the wrist (and of the glass once held) made of overlapping minimum-jerk submovements (Flash & Hogan
1985; overlapping submovements, Morasso & Mussa Ivaldi 1982), so the phases blend: reach (up and back so the fingers
clear the table edge, over the glass, in along the palm normal; the hand opens during the transport and the closure
starts as it decelerates) -> close (grasps.py: `cup_natural` placement, a type-1 chord-model wrap with the natural
thumb) -> lift 12 cm (starts once palm + thumb + 2 fingers press, before the closure ends) -> hold 3 s -> carry +
turn + tilt -> back down while coming upright -> set down -> release overlapped with the withdrawal. Per tick: the
wrist goal (before the grasp: the planned wrist pose, homed on the measured error once the hand is slow; while held:
the planned glass motion applied rigidly to the commanded wrist, plus an integral of the glass's measured pose error,
which removes the arm's sag under the load) -> damped least-squares IK on the right arm (warm-started from the
previous solution) -> PD targets. Grip effort 0.15 (fingers) / 0.12 (thumb, little), i.e. 12-15 % of the flexion caps;
the thumb is commanded inside grasps.py's power envelope.

Bodies (VARIANTS; `--preset NAME` = hoigenbench.sim.body.BODY_PRESETS): "v2" (drink_water's body), "v3" (the finished
preset v3; results in v3p_*), "v3-pre" (an early v3, kept for comparison). BODY_CFG holds per-body controller
settings: on v3 the thumb closes 3 deg less abducted / 4 deg less opposed / 5 deg less MCP-flexed, which keeps the palm
on the glass (v2 unchanged).

Grip regulation (opt-in, `--grip-reg [--grip-mode effort]`, cfg grip_reg, CupPolicy.regulate_grip). Mode "effort"
(2026-11-13): the grip channels' efforts are stepped down while the grip is above 1.6x the slip limit and the glass
does not creep (results in <body>_ns10_geff/). Mode "step" (default): once held, the hand's targets are
pulled back from the planned closure toward the contact posture (alpha 1 -> 0) in halving steps while the grip is
above 1.6x the slip limit and the glass does not creep in the palm (< 1 mm/s, 1 deg/s); on creep it goes back one
step and stays. The arm's approach press is relaxed at the same time. Results in <body>_ns10_greg/.

Run (add `--subject smplx` for the SMPL-X neutral body; its results go to results/body_v3/smplx/cup/):
    .venv/bin/python -m hoigenbench.validation.cup_of_water run --variant v2 --noslip 10 --seed 0 [--video]
    .venv/bin/python -m hoigenbench.validation.cup_of_water run --preset v3 --noslip 10 --seed 0 [--grip-reg]
    .venv/bin/python -m hoigenbench.validation.cup_of_water matrix --preset v3 [--jobs 2] [--video 0] [--grip-reg]
    .venv/bin/python -m hoigenbench.validation.cup_of_water run --preset v3 --body impedance=v4 ...   # extra body keys
`--body KEY=VALUE` (run / matrix / audit, repeatable) adds task.yaml body keys on top of the variant's preset; such
runs go to <variant>+KEY=VALUE_ns<k>[_tag]/. metrics.json records `provenance` (simulator-source hash, time, module
flags such as FOREARM_WRIST_CLEAR) and `audit_runtime` (no force applied to the glass or its water on any tick; the
parameters that could hold it unchanged since the audit); a failed runtime guard fails the run.
    .venv/bin/python -m hoigenbench.validation.cup_of_water audit [--variant v3]
    .venv/bin/python -m hoigenbench.validation.cup_of_water summary
    .venv/bin/python -m hoigenbench.validation.cup_of_water rerender RUN_DIR [--render skin|colliders] [--no-views]
`rerender` redraws a saved run's keyframes from its traj.npz (no simulation): `--render skin` draws the person as the
SMPL-X skin posed on the simulated links (hoigenbench.report.skin) into keyframe_*_skin.png, keyframes_skin.png and
hold_views_skin.png next to the run. SMPL-X's mesh may not be redistributed: these PNGs stay local (never in a site or
viewer bundle). `run --render skin --video` does the same after the run; the default output is unchanged.
Results: results/body_v3/cup/<variant>_ns<noslip>/<seed>/{metrics.json, traj.npz, scene.xml, run.log, video.mp4,
keyframe_*.png}, replay bundles (hoigenbench.viz.replay format, with particles) in
results/body_v3/cup/viewer/<variant>_ns<noslip>/cup_of_water_s<seed>/, and results/body_v3/cup/summary.{json,md}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from hoigenbench.sim.objects import particles as P
from hoigenbench.sim.objects._geom import f, inside_profile, profile_volume, quat_to_mat, ring_of_boxes
from hoigenbench.sim.objects.base import BuildContext, ObjectParts, register
from hoigenbench.sim.objects.cup import PROP_CONTACT, build_cup, cup_dims
from hoigenbench.validation.grasp_wrap import END_MARGIN_DEG

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS = REPO / "results" / "body_v3" / "cup"

# ---- body variants (task.yaml `body:`) ------------------------------------------------------------------------------
# Every variant names its preset: an override naming a preset replaces task.yaml's whole body block
# (body.merge_body), so the variant does not depend on what drink_water's task.yaml says (since 2026-11-13 it is
# SMPL-X neutral on preset v3; before, c000 on body v2, which "v2" used to merge into).
VARIANTS: dict[str, dict] = {
    "v2": {"preset": "v2"},                                              # drink_water version 1's body (BODY_PRESETS)
    "v3": {"preset": "v3"},                                              # body v3, the finished preset (BODY_PRESETS)
    # v3 "so far" of the first round (2026-11-12 afternoon: capsules, contact v3, limits v3, selfcol v2), kept for
    # comparison; its result directories were renamed from v3_* to v3-pre_*
    "v3-pre": {"preset": "v2", "colliders": "capsule", "contact": "v3", "limits": "v3"},
}
# ---- subjects -------------------------------------------------------------------------------------------------------
# Explicit too (task.yaml's subject changed on 2026-11-13). "c000": the SOMA-X subject of the 2026-11-12 runs, on its
# 0.40 m seat (drink_water version 1); "smplx": the SMPL-X neutral body (betas 0) on task.yaml's 0.41 m seat
# (drink_water version 2). Results of each go to their own folder.
SUBJECTS: dict[str, dict] = {
    "c000": {"subject": {"set": "clinicians", "version": "v2", "id": "c000"}, "seat_height": 0.40,
             "results": REPO / "results" / "body_v3" / "cup"},
    "smplx": {"subject": {"set": "smplx", "version": "v1_1", "id": "neutral"}, "seat_height": None,
              "results": REPO / "results" / "body_v3" / "smplx" / "cup"},
}
DEFAULT_SUBJECT_KEY = "c000"


def subject_key(s: str | dict | None) -> str:
    """'c000' / 'smplx' (or a subject dict / 'set/version/id' naming one of them) -> the SUBJECTS key."""
    if s is None:
        return DEFAULT_SUBJECT_KEY
    if isinstance(s, str) and s in SUBJECTS:
        return s
    d = s if isinstance(s, dict) else dict(zip(("set", "version", "id"), str(s).split("/")))
    for k, v in SUBJECTS.items():
        if all(v["subject"].get(x) == d.get(x) for x in ("set", "version", "id")):
            return k
    raise ValueError(f"unknown cup-of-water subject {s!r}; known: {sorted(SUBJECTS)}")


def results_root(subject: str | dict | None = None) -> Path:
    return SUBJECTS[subject_key(subject)]["results"]
DIR_NAME = {"v2": "v2", "v3": "v3p", "v3-pre": "v3-pre"}     # results/body_v3/cup/<DIR_NAME>_ns<noslip>/<seed>
# Per-body controller settings on top of CFG (preset v3): the v2 thumb closure (0, 33, 32, 30, 25) pushed the
# glass off the palm on body v3 in 1-2 of 3 seeds (palm 3 N, thumb 52-54 N); 3 deg less abduction, 4 deg less
# opposition and 5 deg less MCP flexion keep the palm on (19-21 N in 3 of 3 seeds) with the CMC abduction at ~30 deg,
# 10 deg off its 40 deg limit (a screen, 2026-11-12). Body v2 is unchanged.
BODY_CFG: dict[str, dict] = {
    "v3": {"shape_over": {"thumb_close_deg": (0.0, 30.0, 28.0, 25.0, 25.0)}},
}


def resolved_body(variant: str, body_extra: dict | None = None) -> dict:
    """The full task.yaml `body:` block of a variant (preset expanded), with any extra body keys on top."""
    from hoigenbench.sim.body import resolve_body
    return resolve_body({**VARIANTS[variant], **(body_extra or {})})


def sim_source_hash() -> str:
    """Hash of hoigenbench/sim/**/*.py (the physics a result was measured on; the same hash as the functional
    suite's functional.source_hash)."""
    h = hashlib.sha1()
    for p in sorted((REPO / "hoigenbench" / "sim").rglob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def provenance() -> dict:
    """What a result was measured on: the simulator-source hash, the time, and the module flags that change the
    physics without a body key (wrist clearance, material friction, light tips)."""
    from hoigenbench.sim import colliders as _C, contact_model as _CM
    return {"sim_source": sim_source_hash(), "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "flags": {"FOREARM_WRIST_CLEAR": bool(getattr(_C, "FOREARM_WRIST_CLEAR", False)),
                      "MATERIAL_FRICTION": bool(getattr(_CM, "MATERIAL_FRICTION", False)),
                      "LIGHT_TIPS": bool(getattr(_CM, "LIGHT_TIPS", False))}}


def _guard_ids(model, scene) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bodies, dofs and geoms of the glass (its subtree) and its water particles: what nothing but contact and
    gravity may act on."""
    pb = getattr(scene, "particle_body", None)
    bodies = sorted(_subtree(model, "cup") | {int(b) for b in (pb if pb is not None else [])})
    dofs = [int(model.body_dofadr[b]) + i for b in bodies for i in range(int(model.body_dofnum[b]))
            if int(model.body_dofadr[b]) >= 0]
    geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in set(bodies)]
    return np.asarray(bodies, np.int64), np.asarray(dofs, np.int64), np.asarray(geoms, np.int64)


def model_fingerprint(model, bodies: np.ndarray, geoms: np.ndarray) -> str:
    """Hash of every model parameter that could hold or lighten the glass other than the hand's contacts: gravity,
    step and solver options, the guarded bodies' mass / inertia / gravity compensation, the guarded geoms' contact
    parameters and size, equalities, and any explicit pair touching a guarded geom. (The hand pads' friction is
    rewritten every step by the fingertip law, pads.py, by design: not part of it.)"""
    h = hashlib.sha1()
    o = model.opt
    for x in (o.gravity, o.timestep, o.impratio, o.noslip_iterations, o.iterations, o.tolerance, o.cone,
              o.disableflags, o.enableflags):
        h.update(np.asarray(x, np.float64).tobytes())
    for arr in (model.body_mass, model.body_inertia, model.body_gravcomp):
        h.update(np.asarray(arr)[bodies].astype(np.float64).tobytes())
    for arr in (model.geom_friction, model.geom_solref, model.geom_solimp, model.geom_solmix, model.geom_margin,
                model.geom_gap, model.geom_size, model.geom_contype, model.geom_conaffinity, model.geom_condim,
                model.geom_priority):
        h.update(np.asarray(arr)[geoms].astype(np.float64).tobytes())
    h.update(np.asarray(model.eq_active0, np.float64).tobytes())
    h.update(np.asarray(model.eq_data, np.float64).tobytes())
    if model.npair:
        gs = set(int(g) for g in geoms)
        sel = [i for i in range(model.npair) if int(model.pair_geom1[i]) in gs or int(model.pair_geom2[i]) in gs]
        h.update(np.asarray(sel, np.int64).tobytes())
        if sel:
            for arr in (model.pair_friction, model.pair_solref, model.pair_solimp, model.pair_margin):
                h.update(np.asarray(arr)[sel].astype(np.float64).tobytes())
    return h.hexdigest()[:16]


def variant_for_preset(name: str) -> str:
    """--preset NAME (hoigenbench.sim.body.BODY_PRESETS) -> the variant label used here."""
    from hoigenbench.sim.body import BODY_PRESETS
    name = str(name).lower()
    if name not in BODY_PRESETS:
        raise ValueError(f"unknown body preset {name!r}; known: {sorted(BODY_PRESETS)}")
    return name                     # "v2" and "v3" are both labels here


NOSLIP = (10, 0)
SEEDS = (0, 1, 2)

CUP_XY = (0.16, 0.11)          # m, cup base on the table (drink_water: (0.13, 0.22), out of the right arm's easy reach)
# The glass: drink_water's tumbler (cup.py: inner radius 27 -> 32 mm, 3 mm wall, 200 g) made 20 mm taller (rim at 100 mm
# instead of 80, same taper): with this hand a power grasp centred 52 mm up put the index and thumb tips 0-20 mm ABOVE
# the 80 mm rim, over the opening; on the taller glass both stay on its side wall. 272 ml to the rim.
CUP_PARAMS = {"inner_radius_bottom": 0.027, "inner_radius_top": 0.0333, "inner_height": 0.095, "wall": 0.003}
FILL = 0.75                    # fill level as a fraction of the interior height (the visible level; 72 % of the volume)
V_P = 2.8e-7                   # m^3 per particle at r 3.5 mm, calibrated in this cup (bottle.py V_P_CALIBRATED)


# =====================================================================================================================
# scene: the water cup
# =====================================================================================================================
def n_particles_for(fill: float = FILL, params: dict | None = None) -> int:
    """Particles whose settled volume (count * V_P) fills the interior to `fill` of its height."""
    d = cup_dims(CUP_PARAMS if params is None else params)
    return int(round(profile_volume(d["interior_profile"], d["z0"] + fill * d["H"]) / V_P))


def _settle_container_xml(d: dict) -> str:
    """The cup's interior as static world geoms (floor at the inner floor height, the tapered wall to the rim, then a
    vertical extension up to 0.4 m for the loose random start)."""
    ga = PROP_CONTACT + ' contype="1" conaffinity="1"'
    g = [f'<geom name="s_floor" type="cylinder" size="{f(d["rb"] + d["t"])} 0.005" pos="0 0 {f(d["z0"] - 0.005)}" {ga}/>']
    g += ring_of_boxes("s_wall", (d["rb"], d["z0"] - 0.002), (d["rt"], d["rim_z"]), d["t"], d["n"], ga, extend=0.001)
    g += ring_of_boxes("s_ext", (d["rt"], d["rim_z"]), (d["rt"], 0.40), d["t"], d["n"], ga, extend=0.001,
                       start_index=d["n"])
    return "".join(g)


def settled_fill(n: int, params: dict | None = None, seconds: float = 3.0, dt: float = 0.002) -> np.ndarray:
    """Settled particle centres (cup frame) for `n` particles, simulated once in the cup's interior and cached on disk
    (hoigenbench/validation/data/cup_fill_<hash>.npz, keyed by every input, like particles.settled_positions)."""
    d = cup_dims(params or {})
    pp = dict(P.PARTICLE_DEFAULTS)
    mass = pp["density_water"] * V_P
    key = {"kind": "cup_fill", "rb": d["rb"], "rt": d["rt"], "H": d["H"], "t": d["t"], "z0": d["z0"], "n_sides": d["n"],
           "N": int(n), "mass": mass, "p": {k: v for k, v in pp.items() if k != "rgba"},
           "dampratio": P.water_dampratio(), "seconds": seconds, "dt": dt, "v": 1}
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:12]
    path = DATA_DIR / f"cup_fill_{h}.npz"
    if path.exists():
        with np.load(path) as z:
            return z["pos"].copy()
    init = P.random_in_cylinder(int(n), pp["radius"], d["rb"], d["z0"], rng=np.random.default_rng(0))
    pos, info = P._settle(_settle_container_xml(d), init, mass, pp, seconds, dt)
    prof = d["interior_profile"]
    inside = inside_profile(pos, [[prof[0][0] - 1e-3, prof[0][1]], [prof[1][0] + 0.01, prof[1][1]]])
    if not inside.all():
        raise RuntimeError(f"cup fill: {int((~inside).sum())} of {n} particles settled outside the cup")
    P._atomic_save(path, pos=pos, key=json.dumps(key, sort_keys=True, default=float), info=json.dumps(info))
    return pos


@register("water_cup")
def build_water_cup(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """drink_water's cup (cup.py) without its hidden backing cylinder, filled with `fill_count` particles (default:
    FILL of the interior). params: cup.py's keys + fill_count, fill_name, keep_backing (default False)."""
    params = dict(params or {})
    n = int(params.pop("fill_count", n_particles_for(FILL, {k: v for k, v in params.items()
                                                             if k not in ("fill_name", "keep_backing")})))
    fill = str(params.pop("fill_name", "water"))
    keep_backing = bool(params.pop("keep_backing", False))
    parts = build_cup(name, params, ctx)
    if not keep_backing:
        xml, k = re.subn(rf'<geom name="{re.escape(name)}_back"[^>]*/>\s*', "", parts.worldbody)
        assert k == 1, "cup.py's backing cylinder not found"
        parts.worldbody = xml
    d = cup_dims(params)
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    parts.constants[name]["backing_cylinder"] = keep_backing
    if n > 0:
        local = settled_fill(n, params)
        world = pos + local @ quat_to_mat(quat).T
        pp = dict(P.PARTICLE_DEFAULTS)
        m_p = pp["density_water"] * V_P
        pnames = P.particle_names(fill, n)
        parts.worldbody += "\n" + P.particle_bodies_xml(pnames, world, m_p, pp)
        parts.entities[fill] = pnames
        parts.particles = pnames
        parts.unlogged_self_contacts = pnames
        parts.init_qpos = {nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for nm, x in zip(pnames, world)}
        parts.constants["_top"] = {"particles": {"entity": fill, "N": n, "radius": pp["radius"], "v_p": V_P,
                                                 "start_container": name, "mass_each": round(m_p, 9),
                                                 "total_volume": round(n * V_P, 12)}}
        parts.constants[name]["fill_fraction"] = round(n * V_P / d["V_cup"], 4)
    return parts


def parse_body_extra(items) -> dict:
    """`--body KEY=VALUE` (repeatable) -> extra task.yaml body keys on top of the variant's preset, validated against
    hoigenbench.sim.body.BODY_KEYS (e.g. impedance=v4, grip_floor=0.02)."""
    from hoigenbench.sim.body import BODY_KEYS
    out = {}
    for kv in items or []:
        if "=" not in kv:
            raise ValueError(f"--body expects KEY=VALUE, not {kv!r}")
        k, v = (x.strip() for x in kv.split("=", 1))
        if k not in BODY_KEYS:
            raise ValueError(f"unknown body key {k!r}; known: {', '.join(BODY_KEYS)}")
        out[k] = v
    return out


def body_suffix(body_extra: dict | None) -> str:
    """Result-folder suffix of extra body keys: '' or '+impedance=v4+grip_floor=0.02' (sorted)."""
    return "".join(f"+{k}={v}" for k, v in sorted((body_extra or {}).items()))


def scene_overrides(variant: str = "v2", noslip: int = 10, cup_xy=CUP_XY, n_water: int | None = None,
                    duration: float = 40.0, yaw_deg: float = 0.0, subject: str | dict | None = None,
                    cup_params: dict | None = None, body_extra: dict | None = None) -> dict:
    """build_scene overrides on tasks/drink_water/task.yaml: the cup only (water_cup), the subject (SUBJECTS; default
    c000), the body variant (an explicit preset) plus any extra body keys (`--body KEY=VALUE`), noslip. The seat
    height is set by build() (it needs the task's furniture list)."""
    cup = {"name": "cup", "type": "water_cup", "on_table": [float(cup_xy[0]), float(cup_xy[1])],
           "params": {**CUP_PARAMS, **(cup_params or {}), **({} if n_water is None else {"fill_count": int(n_water)})}}
    if yaw_deg:
        cup["yaw_deg"] = float(yaw_deg)
    return {"scene": {"objects": [cup]}, "subject": dict(SUBJECTS[subject_key(subject)]["subject"]),
            "body": {**VARIANTS[variant], **(body_extra or {})}, "assist": False,
            "physics": {"noslip_iterations": int(noslip), "iterations": 300},
            "episode": {"duration_s": float(duration), "settle_s": 0.5}}


def build(variant: str = "v2", noslip: int = 10, subject: str | dict | None = None, **kw):
    """(task, overrides, scene) for a variant and subject (SUBJECTS: the subject's own seat height); kw go to
    scene_overrides (cup_xy, n_water, cup_params, body_extra, ...)."""
    import copy
    import warnings
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    ov = scene_overrides(variant, noslip, subject=subject, **kw)
    seat = SUBJECTS[subject_key(subject)]["seat_height"]
    if seat is not None:
        furn = copy.deepcopy(task.spec.get("scene", {}).get("furniture", []))
        for it in furn:
            if it.get("type") == "chair":
                it["params"] = {**it.get("params", {}), "seat_height": float(seat)}
        ov["scene"]["furniture"] = furn
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="body.limits")      # stiff limits without noslip: measured here
        sc = build_scene(task, ov)
    return task, ov, sc


# =====================================================================================================================
# no-glue audit
# =====================================================================================================================
def _subtree(model, root: str) -> set[int]:
    import mujoco
    r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root)
    out = set()
    if r < 0:
        return out
    for b in range(model.nbody):
        a = b
        while a > 0 and a != r:
            a = int(model.body_parentid[a])
        if a == r:
            out.add(b)
    return out


def audit(model, env=None, cup: str = "cup") -> dict:
    """Everything in the compiled model (and the Env, if given) that could hold the cup other than contact friction,
    and whether any of it involves the cup, its water or a hand. `ok` is True iff nothing does.

    Lists: equalities (all types; welds separately), mocap bodies, invisible colliders (contype|conaffinity != 0 and
    rgba alpha 0 or group >= 3) with the bodies they could touch, explicit contact pairs and excludes, gravity
    compensation on non-human bodies, actuators whose transmission is not a human joint/tendon, runtime hooks and the
    assist. Also reports the hand-cup contact parameters MuJoCo will use (friction = max of the two geoms).

    Explicit `<pair>` rule (2026-11-13): a pair only sets the contact parameters of two colliders that would collide
    anyway, so it is glue only if it touches the guarded entities. Human-human pairs are selfcol v3's self-collision
    (counted as selfcol_pairs_human_human); human-furniture pairs are contact v3's seat tissue (pelvis / thighs on
    the chair pan with a soft solref / solimp; counted as tissue_pairs_human_furniture); any pair involving the cup,
    its water or a hand is a violation, as before. Skin-material pairs (contact v3 contact_model.MATERIAL_FRICTION, a
    skin geom x an object geom) are allowed only if they equal the skin geom's own contact (condim, solref, solimp,
    margin, gap) with its friction x one factor f <= 1 (counted as material_pairs_skin_object); otherwise the rules
    above apply."""
    import mujoco
    m = model
    bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{int(b)}"
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f"geom{int(g)}"
    human = _subtree(m, "Hips")
    hands = _subtree(m, "RightHand") | _subtree(m, "LeftHand")
    cup_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cup)
    cup_set = _subtree(m, cup) if cup_id >= 0 else set()
    water = {b for b in range(m.nbody) if re.fullmatch(r"water_p\d+", bname(b))}
    guarded = {"cup": cup_set, "water": water, "hand": hands}

    def tags(bodies) -> list[str]:
        return sorted({k for k, s in guarded.items() for b in bodies if b in s})

    def eq_bodies(i) -> tuple[list[int], str, str]:
        t = int(m.eq_type[i])
        o1, o2 = int(m.eq_obj1id[i]), int(m.eq_obj2id[i])
        if t in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
            objtype = int(m.eq_objtype[i]) if hasattr(m, "eq_objtype") else int(mujoco.mjtObj.mjOBJ_BODY)
            if objtype == int(mujoco.mjtObj.mjOBJ_SITE):
                b1, b2 = int(m.site_bodyid[o1]), (int(m.site_bodyid[o2]) if o2 >= 0 else 0)
            else:
                b1, b2 = o1, max(o2, 0)
            return [b1, b2], bname(b1), bname(b2)
        if t == int(mujoco.mjtEq.mjEQ_JOINT):
            b1 = int(m.jnt_bodyid[o1])
            b2 = int(m.jnt_bodyid[o2]) if o2 >= 0 else 0
            return [b1, b2], m.joint(o1).name, (m.joint(o2).name if o2 >= 0 else "-")
        if t == int(mujoco.mjtEq.mjEQ_TENDON):
            return [], m.tendon(o1).name, (m.tendon(o2).name if o2 >= 0 else "-")
        return [], str(o1), str(o2)

    eqs = []
    for i in range(m.neq):
        bodies, a, b = eq_bodies(i)
        eqs.append({"name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, i) or f"eq{i}",
                    "type": mujoco.mjtEq(int(m.eq_type[i])).name.replace("mjEQ_", "").lower(), "obj1": a, "obj2": b,
                    "active": bool(m.eq_active0[i]), "involves": tags(bodies)})
    mocap = [{"body": bname(b), "involves": tags([b]) + (["attached by equality"] if any(
        bname(b) in (e["obj1"], e["obj2"]) for e in eqs) else [])} for b in range(m.nbody) if m.body_mocapid[b] >= 0]

    def can_touch(g, bodies) -> bool:
        for h in range(m.ngeom):
            if int(m.geom_bodyid[h]) in bodies and ((m.geom_contype[g] & m.geom_conaffinity[h]) or
                                                     (m.geom_contype[h] & m.geom_conaffinity[g])):
                return True
        return False

    invisible = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        if m.geom_rgba[g, 3] == 0 or m.geom_group[g] >= 3:
            b = int(m.geom_bodyid[g])
            invisible.append({"geom": gname(g), "body": bname(b), "group": int(m.geom_group[g]),
                              "alpha": round(float(m.geom_rgba[g, 3]), 3), "involves": tags([b]),
                              "can_touch": [k for k, s in guarded.items() if s and can_touch(g, s)]})
    pairs, n_selfcol_pairs, n_tissue_pairs, n_material_pairs, n_support_pairs = [], 0, 0, 0, 0
    # object-on-support friction pairs (contact_model.SUPPORT_FRICTION; task option support_friction, drink_water v3+):
    # the same rule as the classified audit (hoigenbench/skills/audit.py): a pair recorded in the model's hgb_support
    # text is allowed iff support_pairs_audit passes it (the two geoms' own dynamic contact except the sliding friction
    # = the sourced SUPPORT_MU[material], torsion scaled by the same ratio); a recorded pair that differs, or any pair
    # with a human body, falls through to the rules below (a cup / water / hand pair is a violation). 2026-11-15
    # (the 4.0.1 flip; these pairs made the cup tests fail since the friction flip).
    from hoigenbench.sim.contact_model import support_pairs_audit
    support = support_pairs_audit(m)["pairs"]
    for i in range(m.npair):
        g1, g2 = int(m.pair_geom1[i]), int(m.pair_geom2[i])
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if b1 in human and b2 in human:          # selfcol v3's explicit human-human pairs: self-collision, not glue
            n_selfcol_pairs += 1
            continue
        if i in support and support[i][0] and b1 not in human and b2 not in human:
            n_support_pairs += 1
            continue
        if (b1 in human) != (b2 in human):
            # contact v3's skin-material pairs (contact_model.MATERIAL_FRICTION): allowed only if the pair is the skin
            # geom's own contact (condim, solref, solimp, margin, gap) with its friction x one factor f <= 1 (glass the
            # reference): it can lower the skin's friction, never add grip. Anything else falls through to the rules
            # below (a hand / cup / water pair is a violation).
            hg = g1 if b1 in human else g2
            f = float(m.pair_friction[i, 0]) / max(float(m.geom_friction[hg, 0]), 1e-12)
            same = (int(m.pair_dim[i]) == int(m.geom_condim[hg]) and np.allclose(m.pair_solref[i], m.geom_solref[hg])
                    and np.allclose(m.pair_solimp[i], m.geom_solimp[hg])
                    and np.isclose(m.pair_margin[i], max(m.geom_margin[g1], m.geom_margin[g2]))
                    and np.isclose(m.pair_gap[i], max(m.geom_gap[g1], m.geom_gap[g2])))
            scaled = np.allclose(m.pair_friction[i], f * m.geom_friction[hg][[0, 0, 1, 2, 2]], rtol=1e-6, atol=1e-9)
            if same and scaled and 0.0 < f <= 1.0 + 1e-9:
                n_material_pairs += 1
                continue
        inv = tags([b1, b2])
        if not inv and (b1 in human or b2 in human):
            n_tissue_pairs += 1                  # contact v3's seat tissue: a human link on the furniture, no glass / hand
            continue
        pairs.append({"geom1": gname(g1), "geom2": gname(g2), "friction": [round(float(x), 4) for x in m.pair_friction[i]],
                      "involves": inv or ["non-human pair"]})
    excl = []
    for i in range(m.nexclude):
        sig = int(m.exclude_signature[i])
        b1, b2 = sig >> 16, sig & 0xFFFF
        t = tags([b1, b2])
        if t and not ({b1, b2} <= human):           # human-human excludes are self-collision filtering (the self-collision audit)
            excl.append({"body1": bname(b1), "body2": bname(b2), "involves": t})
    gravcomp = [{"body": bname(b), "gravcomp": float(m.body_gravcomp[b]), "involves": tags([b])}
                for b in range(m.nbody) if m.body_gravcomp[b] != 0 and b not in human]
    acts = []
    for a in range(m.nu):
        tt, tid = int(m.actuator_trntype[a]), int(m.actuator_trnid[a, 0])
        if tt == int(mujoco.mjtTrn.mjTRN_JOINT):
            b = int(m.jnt_bodyid[tid])
            if b in human:
                continue
            acts.append({"actuator": m.actuator(a).name, "body": bname(b), "involves": tags([b])})
        elif tt != int(mujoco.mjtTrn.mjTRN_TENDON):
            acts.append({"actuator": m.actuator(a).name, "trntype": tt, "involves": ["non-joint transmission"]})
    # hand-cup contact parameters MuJoCo will use for a finger on the glass wall: the geom with the higher priority
    # sets friction and condim; equal priorities -> the per-component maximum (and condim max)
    fr: dict[str, int] = {}
    mus: dict[str, list] = {"rigid": [], "pad": []}
    wall = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in cup_set and (m.geom_contype[g] or m.geom_conaffinity[g])
            and m.geom_size[g][0] > 0 and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX)]
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in hands or not (m.geom_contype[g] or m.geom_conaffinity[g]) or not wall:
            continue
        c = wall[0]
        if not ((m.geom_contype[g] & m.geom_conaffinity[c]) or (m.geom_contype[c] & m.geom_conaffinity[g])):
            continue
        kind = "pad" if "_pad" in bname(m.geom_bodyid[g]) else "rigid"
        pg, pc = int(m.geom_priority[g]), int(m.geom_priority[c])
        if pg != pc:
            src = g if pg > pc else c
            mu = tuple(round(float(m.geom_friction[src, k]), 5) for k in range(3))
            cd = int(m.geom_condim[src])
            rule = "skin (priority)" if src == g else "glass (priority)"
        else:
            mu = tuple(round(float(max(m.geom_friction[g, k], m.geom_friction[c, k])), 5) for k in range(3))
            cd = int(max(m.geom_condim[g], m.geom_condim[c]))
            rule = "max"
        key = f"{kind} condim {cd} friction ({mu[0]:g}, {mu[1]:g}, {mu[2]:g}) [{rule}]"
        fr[key] = fr.get(key, 0) + 1
        mus[kind].append(mu)
    mu_rigid = [x[0] for x in mus["rigid"]] or [1.0]
    hand_cup = {"by_geom": fr,
                "mu_sliding": round(float(np.median(mu_rigid)), 4),
                "torsion_m": {k: [round(min(x[1] for x in v), 5), round(max(x[1] for x in v), 5)] for k, v in mus.items() if v}}
    hooks, assist = [], None
    if env is not None:
        hooks = [type(h).__name__ for h in env.hooks]
        assist = None if env.assist is None else dict(env.assist.cfg)
    viol = ([f"equality {e['name']} ({e['type']}) involves {e['involves']}" for e in eqs if e["involves"]]
            + [f"mocap body {x['body']} involves {x['involves']}" for x in mocap if x["involves"]]
            + [f"invisible collider {x['geom']} on {x['body']} (involves {x['involves']}, can touch {x['can_touch']})"
               for x in invisible if x["involves"] or x["can_touch"]]
            + [f"contact pair {x['geom1']}-{x['geom2']} involves {x['involves']}" for x in pairs]
            + [f"exclude {x['body1']}-{x['body2']} involves {x['involves']}" for x in excl]
            + [f"gravity compensation on {x['body']}" for x in gravcomp if x["involves"]]
            + [f"actuator {x['actuator']} on {x.get('body')}" for x in acts]
            + [f"runtime hook {h}" for h in hooks]
            + (["assist is on"] if assist else []))
    return {"ok": not viol, "violations": viol,
            "counts": {"equalities": m.neq, "welds": sum(e["type"] == "weld" for e in eqs), "mocap_bodies": len(mocap),
                       "invisible_colliders": len(invisible), "contact_pairs": len(pairs),
                       "selfcol_pairs_human_human": n_selfcol_pairs, "tissue_pairs_human_furniture": n_tissue_pairs,
                       "material_pairs_skin_object": n_material_pairs,
                       "support_pairs_object_table": n_support_pairs,
                       "nonhuman_excludes": len(excl),
                       "nonhuman_gravcomp": len(gravcomp), "nonhuman_actuators": len(acts), "hooks": len(hooks)},
            "equalities": eqs, "welds": [e for e in eqs if e["type"] == "weld"], "mocap": mocap,
            "invisible_colliders": invisible, "contact_pairs": pairs, "excludes": excl, "gravcomp": gravcomp,
            "actuators": acts, "hooks": hooks, "assist": assist, "hand_cup_contact": hand_cup,
            "guarded": {k: len(v) for k, v in guarded.items()}}


def assert_no_glue(model, env=None) -> dict:
    a = audit(model, env)
    assert a["ok"], "glue found:\n  " + "\n  ".join(a["violations"])
    assert a["guarded"]["cup"] >= 1 and a["guarded"]["hand"] >= 20, a["guarded"]
    return a


# =====================================================================================================================
# controller
# =====================================================================================================================
def _rv(R) -> np.ndarray:
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_matrix(R).as_rotvec()


def _ex(w) -> np.ndarray:
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_rotvec(np.asarray(w, float)).as_matrix()


def _rx(deg: float) -> np.ndarray:
    return _ex([math.radians(deg), 0.0, 0.0])


def level(R) -> np.ndarray:
    """R with its z axis turned (minimally) onto world z: the same heading, upright."""
    z = np.asarray(R, float)[:, 2]
    w = np.cross(z, [0.0, 0.0, 1.0])
    n = np.linalg.norm(w)
    if n < 1e-12:
        return np.asarray(R, float).copy()
    ang = math.atan2(n, float(z[2]))
    return _ex(w / n * ang) @ np.asarray(R, float)


def mj(u: float) -> float:
    """Minimum-jerk position profile 0 -> 1 on u in [0, 1]."""
    u = min(max(float(u), 0.0), 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


class PoseTrack:
    """A pose trajectory made of overlapping minimum-jerk submovements (each a world-frame step from the previous
    submovement's target to its own): p(t) = p0 + sum_k s_k(t) dp_k, R(t) = prod_k exp(s_k(t) w_k) R0 (later steps on
    the left), s_k = minjerk((t - t0_k) / T_k). Submovements that overlap blend into one smooth, curved movement (no
    stop at the via-points); once all are done the pose is exactly the last target."""

    def __init__(self, p, R):
        self.p0, self.R0 = np.array(p, float), np.array(R, float)
        self.subs: list[tuple[float, float, np.ndarray, np.ndarray, str]] = []
        self.p_end, self.R_end = self.p0.copy(), self.R0.copy()

    def add(self, t0: float, T: float, p=None, R=None, label: str = "") -> float:
        p = self.p_end if p is None else np.asarray(p, float)
        R = self.R_end if R is None else np.asarray(R, float)
        self.subs.append((float(t0), max(float(T), 1e-3), p - self.p_end, _rv(R @ self.R_end.T), label))
        self.p_end, self.R_end = p.copy(), R.copy()
        return float(t0) + float(T)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.p0.copy(), self.R0.copy()
        for t0, T, dp, w, _ in self.subs:
            s = mj((t - t0) / T)
            if s <= 0.0:
                continue
            p += s * dp
            R = _ex(s * w) @ R
        return p, R

    def speed(self, t: float, dt: float = 1.0 / 60.0) -> float:
        return float(np.linalg.norm(self.at(t + dt)[0] - self.at(t)[0]) / dt)

    @property
    def t_end(self) -> float:
        return max((t0 + T for t0, T, *_ in self.subs), default=0.0)


class Kin:
    """Kinematics + damped least-squares IK on a private copy of the scene (info["scene_xml_path"]; never stepped)."""

    def __init__(self, info: dict):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(info["scene_xml_path"])
        self.d = mujoco.MjData(self.m)
        self.names = list(info["actuator_names"])
        self.idx = {n: i for i, n in enumerate(self.names)}
        m = self.m
        self.qadr = np.full(len(self.names), -1)
        self.dadr = np.full(len(self.names), -1)
        self.lo = np.full(len(self.names), -np.inf)
        self.hi = np.full(len(self.names), np.inf)
        for i, n in enumerate(self.names):
            a = m.actuator(n)
            if int(a.trntype[0]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                j = int(a.trnid[0])
                self.qadr[i], self.dadr[i] = m.jnt_qposadr[j], m.jnt_dofadr[j]
                if m.jnt_limited[j]:
                    self.lo[i], self.hi[i] = m.jnt_range[j]
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))

    def sync(self, qpos) -> None:
        self.d.qpos[:] = qpos
        self.fk()

    def fk(self) -> None:
        self.mj.mj_kinematics(self.m, self.d)
        self.mj.mj_comPos(self.m, self.d)

    def set(self, names, q) -> None:
        for n, v in zip(names, q):
            self.d.qpos[self.qadr[self.idx[n]]] = v
        self.fk()

    def get(self, names) -> np.ndarray:
        return np.array([self.d.qpos[self.qadr[self.idx[n]]] for n in names])

    def body(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def ik(self, body: str, p_t, R_t, names, q_nom=None, w_rot: float = 0.5, w_nom: float = 1e-3, iters: int = 30,
           damping: float = 1e-4, step: float = 0.1, margin: float = 0.0) -> float:
        """Wrist position + orientation IK for `names` (actuator = joint names) from the current qpos; joints kept
        `margin` rad inside their limits; regularised toward q_nom. Returns the final weighted error norm."""
        mj = self.mj
        m, d = self.m, self.d
        ids = np.array([self.idx[n] for n in names])
        qa, da = self.qadr[ids], self.dadr[ids]
        lo, hi = self.lo[ids] + margin, self.hi[ids] - margin
        b = m.body(body).id
        q_nom = None if q_nom is None else np.asarray(q_nom, float)
        err = np.inf
        for _ in range(iters):
            p = d.xpos[b]
            R = d.xmat[b].reshape(3, 3)
            e = np.concatenate([np.asarray(p_t) - p, w_rot * _rv(np.asarray(R_t) @ R.T)])
            mj.mj_jacBody(m, d, self.jacp, self.jacr, b)
            J = np.vstack([self.jacp[:, da], w_rot * self.jacr[:, da]])
            err = float(np.linalg.norm(e))
            q = d.qpos[qa].copy()
            H = J.T @ J + damping * np.eye(len(ids))
            g = J.T @ e
            if q_nom is not None:
                H += w_nom * np.eye(len(ids))
                g += w_nom * (q_nom - q)
            dq = np.clip(np.linalg.solve(H, g), -step, step)
            d.qpos[qa] = np.clip(q + dq, lo, hi)
            self.fk()
            if err < 2e-5:
                break
        return err


ARM = ("R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex", "R_forearm_pron", "R_wrist_flex",
       "R_wrist_dev")
STIFF = ("trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs")
GRIPS = ("R_thumb", "R_index", "R_middle", "R_ring", "R_little", "L_thumb", "L_index", "L_middle", "L_ring", "L_little")
HAND_LINK = {"palm": ("RightHand",), "thumb": ("RightHandThumb1", "RightHandThumb2", "RightHandThumb3"),
             "index": ("RightHandIndex2", "RightHandIndex3", "RightHandIndex4"),
             "middle": ("RightHandMiddle2", "RightHandMiddle3", "RightHandMiddle4"),
             "ring": ("RightHandRing2", "RightHandRing3", "RightHandRing4"),
             "little": ("RightHandPinky2", "RightHandPinky3", "RightHandPinky4")}
Q_GRASP = (35.6, 7.2, 10.5, 53.0, -13.2, -24.1, -14.4)   # deg, ARM order: IK at the grasp (az -20, h 46 mm, CUP_XY)

CFG: dict[str, Any] = dict(
    t_react=0.3,          # s before the reach starts
    az=-20.0,             # deg, palm contact azimuth round the cup axis (from world +x; grasps.py cup recipes)
    h=0.052,              # m, contact height above the cup base (REGIONS cup.body: 0.046; 0.052 keeps the thumb lower
                          # on the cup and the ulnar edge of the hand off the table)
    variant="cup_natural",  # grasps.VARIANTS recipe for the PLACEMENT (tilt 12, cx 88 mm, standoff 4 cm, press 10 mm)
    shape=dict(tilt_deg=12.0, thumb="natural", thumb_pre_deg=(-24.0, 28.0, 30.0, 1.0, -4.0),
               thumb_close_deg=(0.0, 33.0, 32.0, 30.0, 25.0), index=None, palm_pull=False, squeeze=0.1),
                          # grasps.shape(1, ...) kwargs: a chord-model Large Diameter wrap, all four fingers, the natural
                          # thumb (preshape -> closed pose inside the power envelope). The variant's own shape (thumb
                          # under the rim, flexed CMC 38 deg) wedged the cup on the thumb metacarpal 10-25 mm off the palm
    via=(0.17, -0.21, 0.85),  # m, first via-point: up and back, so the fingers clear the table's front edge
    reach_T=(0.75, 0.85, 0.65),   # s, the three reach submovements (via, over the cup, approach)
    reach_lag=(0.4, 0.55),  # s, start of submovements 2 and 3 after the previous one started (overlap)
    above=0.03,           # m, the second submovement ends this far above the standoff pose
    close_at=0.35,        # s after the approach submovement starts: closure begins (during the deceleration)
    close_T=0.9,          # s, closure 0 -> 1 (thumb path first, then the fingers wrap)
    grip=0.15, grip_thumb=0.12, grip_little=0.12,   # grip effort (fraction of the flexion torque caps)
    arm_stiff=1.2,        # R_arm stiffness channel while holding
    lift=0.12, lift_back=0.02, lift_T=1.2,    # m up, m toward the body, s
    lift_wait=1.0,        # s max wait after the closure for the grasp (palm + thumb + 2 fingers) before lifting anyway
    lift_from=0.75,       # the lift may start (once grasped) from this fraction of the closure: the load phase
                          # overlaps the end of the grip build-up, as in human lifts (Johansson & Westling 1984)
    hold_T=3.0,
    mouth_cup=(0.08, -0.04, 0.98),   # m, cup base target toward the mouth (rim ~1.06 m, ~19 cm in front of the lips)
    yaw_deg=40.0,         # deg, the cup (and the hand round it) turns this much about the vertical during the carry: the
                          # fingers come to point forward-left, as when drinking (upright with the forearm raised and
                          # yaw 0 needs the wrist past its radial-deviation limit; IK scan in the docstring of CFG)
    carry_T=1.6,
    tilt_deg=25.0, tilt_at=0.3, tilt_T=1.6,   # tilt (cup top toward the subject) starts tilt_at * carry_T into the carry
    tilt_hold=0.8,        # s at the drinking tilt
    back_T=1.8, back_dz=0.012,      # s, back over the start spot, back_dz above the table, starting at once ...
    untilt_lag=0.35, untilt_T=1.4,  # ... and the cup back upright, starting a little later (while it comes down)
    down_lag=1.4, down_T=0.8, down_dz=-0.002,               # final descent, target slightly below the table top
    release_T=0.6, withdraw=(0.06, 0.04), withdraw_lag=0.25, withdraw_T=0.9,
    park=(0.22, -0.13, 0.84), park_lag=0.6, park_T=1.2, end_hold=0.5,
    ki_reach=3.0, ki_hold=2.5,      # 1/s, integral gains of the wrist / cup error corrections
    off_max=0.05, offR_max=0.35,    # m / rad, clip of those corrections
    w_rot=0.5, ik_iters=25,
    shape_over=None,      # dict: overrides of the variant's shape kwargs (e.g. {"thumb_first": False})
    place_over=None,      # dict: overrides of the variant's placement kwargs (e.g. {"cx": 0.095})
    arm_stiff_close=1.0,  # R_arm stiffness during the approach and the closure
    palm_seek=0.0, seek_rate=0.03, palm_min=2.0,   # m / m/s / N: during the closure, step the wrist in along the
                          # approach direction while the palm presses the cup less than palm_min (at most palm_seek)
    stop_after=None,      # "hold": end after the hold (grasp tuning)
    grasp="library",      # "library": grasps.py's cup recipe (above); "wrap": hoigenbench.validation.grasp_wrap's natural
                          # wrap planned on this hand (palm at the MCP heads, fingers round the near side, thumb curled
                          # round the far shoulder, every thumb joint inside its window; 2026-11-13)
    wrap=dict(h=0.050, tilt=20.0, approach_deg=40.0, pre_thumb="c",
              thumb_az=-145.0, az_tol_deg=5.0, w_thumb_az=1.0, thumb_z=(0.050, 0.075), thumb_flex_min_deg=30.0,
              thumb_opp_min_deg=2.0, thumb_abd_max_deg=None, table_clear=0.020, rim_clear=0.012,
              squeeze=0.08, standoff=0.04, press=0.003, approach_dz=0.02,
              fingers_by=0.4, squeeze_from=0.4, close_T=1.2, grip=0.06, grip_little=0.06, grip_index=0.04,
              index_squeeze=0.0, thumb_from=0.5, thumb_sched={}, grip_thumb=0.15, grip_thumb_hold=0.05,
              thumb_squeeze=0.5, palm_seek=0.04, wait_palm=2.5, seek_rate=0.02, palm_min=1.0, mcp_first=False),
                          # grip / grip_little / squeeze / grip_thumb_hold (2026-11-13 night, seeds 0 and 3): the
                          # lowest efforts that still complete the task; grip 0.045 / thumb 0.04 lost the palm in
                          # the carry (0.5 N) and failed the set-down. Hold grip 24-31 N = 6.3-8.1x load (people:
                          # GF/LF 2.2-3.1), the thumb's 11-12 N being the floor the thumb settles at against the
                          # fingers' squeeze
                          # The wrap of the 2026-11-13 night: the human "C" reach-to-grasp. Plan (grasp_wrap.plan_wrap kwargs): palm 50 mm up at
                          # the MCP heads, knuckle line 20 deg, thumb pad -145 +- 5 deg from the palm contact and 50-75
                          # mm up (w_thumb_az 1.0 makes the azimuth bind), CMC flexion >= 30 (radial <= 27: the
                          # metacarpal lies round the glass instead of pointing up it), pronation >= 2 (off its stop),
                          # thumb capsules >= 12 mm outside the rim circle near the rim height. Preshape "c": the thumb
                          # keeps its closed CMC angles (fully palmarly abducted, perpendicular to the palm, ~50 mm
                          # off the approach axis) with MCP / IP extended, so the open thumb already reaches round
                          # the far side 15 mm off the wall. Approach: 40 deg from the palm normal toward the fingers'
                          # direction, so the glass passes between the thumb and the fingertips (along the palm
                          # normal the same thumb would meet the glass's near shoulder first); the arm seeks in until
                          # the palm registers palm_min. Closure: the fingers close by fingers_by of close_T and
                          # squeeze from squeeze_from (the glass is clamped between the palm and the middle / ring /
                          # little fingers first); the index stays light (grip_index, no squeeze: an index press at
                          # the rim tips the free glass, > 1.2 N at 98 mm overturns a 0.39 kg tumbler on a 60 mm
                          # base); the thumb then flexes MCP / IP from thumb_from, at grip_thumb (0.06 cannot move the
                          # thumb against its passive stiffness: 43 of 55 deg in free air) and holds at
                          # grip_thumb_hold (at 0.06 the fingers' squeeze pushed it back onto its radial stop).
                          # Measured on seed 0 (full body, final physics): thumb contacts at 70-80 mm above the
                          # base (20-30 mm under the rim), palm 5-7 N in the hold, thumb joints 29 / 56 / 16 / 24 /
                          # 37 deg (CMC radial / palmar / pronation, MCP, IP), palmar abduction at the planner's 6 deg
                          # wall (Barakat 2013: 61 +- 4 is the range end people use on a glass this size).
                          # Fallbacks: WRAP_RIM (the night's first full success, thumb hooked over the rim) and
                          # WRAP_SHOULDER (the afternoon's, drops at the set-down) below.
    grip_reg=None,        # dict (opt-in): closed-loop grip regulation while held, see CupPolicy.regulate_grip. Keys:
                          # ratio (goal: total normal force / slip limit), start (s after the hold starts), k_down (1/s,
                          # decay rate of the closure depth alpha), slip_mm / slip_deg (slip in the palm frame since the
                          # regulation started that counts as slipping), bump (alpha step on slip), alpha_min,
                          # relax_press (bool), relax_T (s), mu / load_N (set by run_one from the audit and the scene)
)
# mode "step" (default): halve alpha every 0.55 s while the grip is above 1.6x the slip limit and the glass creeps < 1 mm/s
# (and < 1 deg/s) in the palm after 0.25 s of settling; on creep, go back one step and stay. Mode "strict": alpha decays
# continuously and the first 1 mm / 1 deg of displacement in the palm (settling included) stops it.
# mode "effort" (2026-11-13): the closure targets stay past contact (alpha 1), so each finger's PD saturates at its grip
# channel's torque cap, and the grip channels (effort = fraction of the flexion caps) are stepped down instead
# (x effort_step every dwell + window while the grip is above `ratio` x the slip limit and the glass does not creep);
# on creep, back one step and stay. The grip force then scales with the effort, where lowering alpha toward the
# contact posture left the hand pressing with what its contact posture already compressed (c000: stuck at ~6.5x).
# mode "track" (2026-11-13, with grasp "wrap"): Johansson & Westling-style force tracking. Every tick the grip channels'
# effort e is multiplied by exp(k_track dt log(F_goal / F)), F the measured hand normal force on the glass, F_goal =
# ratio x load / mu_eff with load = m (g + |a|) (weight + the glass's inertial load) and mu_eff the current load-weighted
# friction of the contacts (contact_model.mu_load for the fingertip pads, 1.0 elsewhere): grip tracks load with a
# margin, as people do (safety margin ~20-50 % of the employed grip: Westling & Johansson 1984; Hiramatsu et al. 2015).
# A slip in the palm frame (> slip_mm over `window`) raises e by `bump_track` and the ratio by 20 % (latched up).
# The earlier wrap configuration (results/body_v3/smplx/grasp2/v3p_ns10_wrap_shoulder, 2026-11-13 afternoon): thumb
# curled over the near shoulder of the glass, lifts / holds / carries 6 / 6, drops the glass at the set-down, thumb on
# its radial stop. Reachable with `--set 'wrap=<this dict>'` (JSON) for comparison.
# The first configuration that completed the whole task unassisted on the final body (2026-11-13 night, seed 0:
# lift, carry, set down, 0 spilled) with the thumb's proximal phalanx hooked over the rim's near edge (z 95-100 mm),
# a posture rejected as not human-like; kept for comparison.
WRAP_RIM = dict(approach_deg=0.0, pre_thumb="up", thumb_az=-110.0, az_tol_deg=5.0, w_thumb_az=1.0, grip=0.15,
                grip_little=0.12, squeeze=0.15,
                thumb_z=(0.050, 0.075), thumb_abd_max_deg=32.0, thumb_flex_min_deg=None, thumb_opp_min_deg=2.0,
                thumb_from=0.5, grip_thumb=0.15, grip_thumb_hold=0.06,
                thumb_sched={"cmc_opp": (0.0, 0.4), "cmc_abd": (0.3, 0.8), "cmc_flex": (0.6, 1.0),
                             "mcp_flex": (0.6, 1.0), "ip_flex": (0.6, 1.0)})
WRAP_SHOULDER = dict(h=0.045, tilt=15.0, thumb_az=-110.0, thumb_z=None, table_clear=0.015, rim_clear=0.0,
                     az_tol_deg=25.0, w_thumb_az=0.12, thumb_abd_max_deg=None, thumb_opp_min_deg=None,
                     squeeze=0.15, standoff=0.04, press=0.006, approach_dz=0.0, thumb_from=0.5, thumb_sched={},
                     fingers_by=0.6, squeeze_from=0.8, close_T=1.6, grip_index=None, index_squeeze=1.0,
                     grip_thumb=0.06, grip_thumb_hold=None, thumb_squeeze=0.5, palm_seek=0.0, wait_palm=0.0,
                     seek_rate=0.02, palm_min=1.0, mcp_first=False)
GRIP_REG_DEFAULTS = dict(mode="step", ratio=1.6, start=0.3, step=0.5, dwell=0.25, window=0.3, creep_mm_s=1.0,
                         creep_deg_s=1.0, k_down=1.0, slip_mm=1.0, slip_deg=1.0, bump=0.15, alpha_min=0.0,
                         relax_press=True, relax_T=1.0, mu=1.0, load_N=3.9, effort_step=0.7, effort_min=0.01,
                         k_track=3.0, bump_track=1.4, e_min=0.01, e_max=1.0, a_tau=0.15,
                         lead_s=0.08, slip_mm_s=6.0, reflex_gain=1.4, reflex_latency_s=0.07)
# mode "skill" (2026-11-13 night): hoigenbench.skills.grip.GripRegulator from the lift event (start s after it), the
# reusable regulator: load m |g + a| with the planned glass acceleration fed forward, grip = ratio x load / mu_eff,
# a 70 ms slip reflex, target depth alpha once the channels hit their 5 % floor, a clean release. Results _gskl/.
# Its own defaults (on top of GRIP_REG_DEFAULTS): ratio 1.35 (the middle of people's 20-50 % margin), start 0 (the
# load phase begins at lift-off), alpha_min -0.5 (targets may retreat a little short of the contact posture: with the
# channels at their 5 % floor and the targets at the contact posture the hand still pressed 15 N on the glass, 3.9x
# load; at -0.5 it reaches 10-13 N, 2.9-3.3x, the lowest this hand's floor allows).
SKILL_DEFAULTS = dict(ratio=1.35, start=0.0, alpha_min=-0.5)


class CupPolicy:
    """Reach, grasp, lift, hold, carry + tilt, return, set down, release, withdraw (see the module docstring).
    act(obs) -> {"targets", "stiffness", "grip"} or None when done. `events` logs (t, name) of the stages."""

    def __init__(self, info: dict, cfg: dict | None = None, seed: int = 0, jitter: float = 0.0, short: bool = False):
        from hoigenbench.agents.reference import grasps as G
        self.G = G
        self.cfg = {**CFG, **(cfg or {})}
        self.info = info
        self.kin = Kin(info)
        self.names = list(info["actuator_names"])
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.lo, self.hi = np.asarray(info["actuator_ranges"], float).T
        self.tgt = np.asarray(info["init_targets"], float).copy()
        self.stiff = np.ones(6)
        self.grip = np.ones(10)
        self.links = list(info["link_names"])
        self.objs = list(info["object_names"])
        self.C = info["constants"]
        self.dt = 1.0 / float(info["control_hz"])
        self.short = short
        rng = np.random.default_rng(seed)
        # timing jitter: every duration x (1 + U(-j, j)), every lag + U(-j, j) * 0.2 s
        self.jit = (lambda: 1.0 + rng.uniform(-jitter, jitter)) if jitter else (lambda: 1.0)
        self.events: list[tuple[float, str]] = []
        self.stage = "wait"
        self.t_stage = 0.0
        self.track: PoseTrack | None = None      # wrist (before the grasp, after the release)
        self.ctrack: PoseTrack | None = None     # cup (while held)
        self.hand_fn = None                      # t -> hand targets dict
        self.q_arm = None
        self.off_p = np.zeros(3)
        self.off_R = np.zeros(3)
        self.integrate = "off"
        self.ik_err = 0.0
        self.reg = None                          # grip regulation state (cfg grip_reg)
        self.off_relax = np.zeros(3)
        self.table_z = float(self.C["table"]["z_top"])
        cup = self.C["objects"]["cup"]
        self.rim_z = float(cup["rim_z"])
        (z0, rb), (z1, rt) = cup["interior_profile"]
        wall_out = float(cup["outer_radius"]) - rt              # the wall's horizontal thickness
        self.outer_profile = ((0.0015, rb + wall_out), (self.rim_z, float(cup["outer_radius"])))
        self.obs = None
        self.trace: list[dict] = []
        self.done = False
        self.plan = None                         # grasp "wrap": the grasp_wrap.WrapPlan (cone frame = cup frame)
        self.v_prev = None                       # for the glass's acceleration (grip tracking)
        self.a_filt = 0.0

    # ---- helpers --------------------------------------------------------------------------------------------------
    def jd(self, T: float) -> float:
        return float(T) * self.jit()

    def mark(self, name: str) -> None:
        self.events.append((round(float(self.obs["t"]), 4), name))
        self.stage = name
        self.t_stage = float(self.obs["t"])

    def link(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        from hoigenbench.sim.objects._geom import quat_to_mat
        i = self.links.index(name)
        return self.obs["link_pos"][i].copy(), quat_to_mat(self.obs["link_quat"][i])

    def cup_pose(self) -> tuple[np.ndarray, np.ndarray]:
        from hoigenbench.sim.objects._geom import quat_to_mat
        i = self.objs.index("cup")
        return self.obs["obj_pos"][i].copy(), quat_to_mat(self.obs["obj_quat"][i])

    def forces(self) -> dict[str, float]:
        """Hand segment -> normal force on the cup (N), from the Env's contact summary."""
        seg_of = {l: s for s, ls in HAND_LINK.items() for l in ls}
        out = {s: 0.0 for s in HAND_LINK}
        for c in self.obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if b == "cup" and a in seg_of:
                    out[seg_of[a]] += float(c["force"])
        return out

    def seek_force(self, F: dict | None = None) -> float:
        """The contact force that ends the arm's final advance: the palm's, plus the thumb's when the wrap's "side"
        thumb preshape lies in the palm plane (its thenar meets the glass with the palm)."""
        F = self.forces() if F is None else F
        w = self.cfg.get("wrap") or {}
        return F["palm"] + (F["thumb"] if (self.cfg.get("grasp") == "wrap" and w.get("thumb_counts")) else 0.0)

    def grasped(self, thr: float = 0.5) -> bool:
        F = self.forces()
        return F["palm"] >= thr and F["thumb"] >= thr and sum(F[f] >= thr for f in ("index", "middle", "ring", "little")) >= 2

    def hand_shape(self, close: float) -> dict:
        close = float(np.clip(close, 0.0, 1.0))
        if self.cfg["grasp"] == "wrap":
            return self.wrap_shape(close)
        kw = {**self.cfg["shape"], **(self.cfg["shape_over"] or {})}
        return self.G.shape(1, "R", self.r_grasp, close=close, **kw)

    def wrap_shape(self, close: float) -> dict:
        """Targets along the wrap closure: fingers from the preshape to the planned contact posture by `fingers_by`
        of the closure, the thumb from `thumb_from` to 1 (it trails: the fingers draw the glass onto the palm first,
        a thumb closing with them pinches a free glass against the fingertips and pushes it off the palm); at
        close = 1 the flexors get `squeeze` rad past contact (PD preload, capped by the effort), never nearer than
        END_MARGIN to a joint stop."""
        from hoigenbench.validation.grasp_wrap import END_MARGIN_DEG
        w = self.cfg["wrap"]
        pl = self.plan
        fb = max(w["fingers_by"], 1e-3)
        if w.get("mcp_first"):
            s_mcp = mj(min(1.0, close / (0.6 * fb)))                 # MCP first: the proximal phalanges cage the
            s_curl = mj(max(0.0, (close - 0.3 * fb) / (0.7 * fb)))   # glass against the palm, then the curl wraps
        else:
            s_mcp = s_curl = mj(min(1.0, close / fb))
        u_t = max(0.0, (close - w["thumb_from"]) / max(1.0 - w["thumb_from"], 1e-3))   # thumb phase 0 -> 1
        sched = w.get("thumb_sched") or {}

        def s_thumb(n):
            key = n.split("thumb_", 1)[1]                                 # cmc_flex / cmc_abd / cmc_opp / mcp_flex / ip_flex
            a, b = sched.get(key, (0.0, 1.0))
            return mj((u_t - a) / max(b - a, 1e-3))
        sq_from = float(w.get("squeeze_from", 0.8))                  # fingers: squeeze from here (over 0.2) ...
        ssq_f = mj(max(0.0, (close - sq_from) / 0.2)) * w["squeeze"]
        ssq_t = mj(max(0.0, (close - 0.8) / 0.2)) * w["squeeze"]     # ... the thumb at the end of the closure
        out = {}
        for n, q1 in pl.q_closed.items():
            q0 = pl.q_pre[n]
            if "thumb" in n:
                s_ = s_thumb(n)
            else:
                s_ = s_curl if n.endswith("_curl") else s_mcp
            q = q0 + s_ * (q1 - q0)
            sq = ssq_t * w["thumb_squeeze"] if "thumb" in n else ssq_f * (w.get("index_squeeze", 1.0) if "index" in n else 1.0)
            if n.endswith("_curl"):
                q += 1.5 * sq
            elif n.endswith("_mcp_flex") or n.endswith("thumb_ip_flex"):
                q += sq
            elif n.endswith("thumb_cmc_flex"):
                q += 0.5 * sq
            i = self.idx.get(n)
            if i is not None and not n.endswith("_curl"):
                q = float(np.clip(q, self.lo[i] + math.radians(END_MARGIN_DEG), self.hi[i] - math.radians(END_MARGIN_DEG)))
            out[n] = float(q)
        return out

    def set_hand(self, q: dict) -> None:
        for k, v in q.items():
            i = self.idx.get(k)
            if i is not None:
                self.tgt[i] = np.clip(v, self.lo[i], self.hi[i])

    def set_grip(self, g: float, thumb: float, little: float) -> None:
        self.grip[GRIPS.index("R_thumb")] = thumb
        for f in ("index", "middle", "ring"):
            self.grip[GRIPS.index(f"R_{f}")] = g
        self.grip[GRIPS.index("R_little")] = little
        gi = (self.cfg.get("wrap") or {}).get("grip_index") if self.cfg.get("grasp") == "wrap" else None
        if gi is not None:                 # wrap: the index wraps near the rim; a light index keeps it from tipping
            self.grip[GRIPS.index("R_index")] = gi * (g / max(self.cfg["grip"], 1e-6))   # the glass (scaled with g)

    # ---- planning -------------------------------------------------------------------------------------------------
    def plan_reach(self, t: float) -> None:
        G, c = self.G, self.cfg
        p_cup, R_cup = self.cup_pose()
        self.cup0 = (p_cup, R_cup)
        V = G.VARIANTS[c["variant"]]
        self.r_grasp = G.radius_at(self.outer_profile, c["h"])
        if c["grasp"] == "wrap":
            self.ap = self.wrap_approach(p_cup, R_cup)
        else:
            self.ap = G.approach(1, "R", R_cup[:, 2], p_cup, self.r_grasp, region=(c["h"], c["az"]),
                                 **{**V["place"], **(c["place_over"] or {})})
        w_p, w_R = self.kin_wrist()
        self.track = PoseTrack(w_p, w_R)
        T1, T2, T3 = (self.jd(x) for x in c["reach_T"])
        l2, l3 = (self.jd(x) for x in c["reach_lag"])
        R_mid = _ex(0.5 * _rv(self.ap.R @ w_R.T)) @ w_R
        t1 = t
        self.track.add(t1, T1, p=np.array(c["via"], float), R=R_mid, label="via")
        t2 = t1 + l2
        self.track.add(t2, T2, p=self.ap.pre_pos + np.array([0.0, 0.0, c["above"]]), R=self.ap.R, label="over")
        t3 = t2 + l3
        self.t_reach_end = self.track.add(t3, T3, p=self.ap.pos, R=self.ap.R, label="approach")
        self.t_close = t3 + self.jd(c["close_at"])
        # hand: rest -> open preshape (aperture peaks during the transport) -> grasp preshape -> closure
        q_rest = {n: float(self.tgt[self.idx[n]]) for n in self.names if n.startswith("R_") and n not in ARM
                  and not n.startswith(("R_clav", "R_hip", "R_knee", "R_ankle", "R_toe"))}
        q_pre = self.hand_shape(0.0)
        q_open = {k: (0.35 * v if (k.endswith("_mcp_flex") or k.endswith("_curl")) and "thumb" not in k else v)
                  for k, v in q_pre.items()}
        tp = t1 + 0.65 * (self.t_reach_end - t1)
        t_close, T_close = self.t_close, self.jd(c["close_T"])
        self.t_closed = t_close + T_close

        def hand(tt):
            if tt < tp:
                s = mj((tt - t1) / (tp - t1))
                return {k: q_rest.get(k, q_open[k]) + s * (q_open[k] - q_rest.get(k, q_open[k])) for k in q_open}
            if tt < t_close:
                s = mj((tt - tp) / max(t_close - tp, 1e-3))
                return {k: q_open[k] + s * (q_pre[k] - q_open[k]) for k in q_pre}
            return self.hand_shape((tt - t_close) / T_close)
        self.hand_fn = hand

    def wrap_approach(self, p_cup, R_cup):
        """grasp "wrap": plan the natural wrap on this subject's hand (grasp_wrap.plan_wrap, cached on disk per hand
        and glass) and turn it into the controller's Approach: the plan's hand frame (cone frame: glass base at the
        origin, axis up, palm contact at azimuth 0) is set on the glass with the palm at cfg az, the final wrist target
        `press` m past the planned pose along the palm normal, the standoff pose `standoff` m before it."""
        from hoigenbench.validation.grasp_wrap import cached_plan, Cone
        c = self.cfg
        w = c["wrap"]
        body, subject = c["_body"], c["_subject"]
        (z0, rb), (z1, rt) = self.outer_profile
        cone = Cone(float(z0), float(rb), float(z1), float(rt), mass=float(c["_load_N"]) / 9.81)
        extra = {k: w[k] for k in ("rim_clear", "rim_band", "w_thumb_az", "az_tol_deg", "thumb_abd_max_deg",
                                   "thumb_pp_az_deg", "pre_thumb", "thumb_flex_min_deg", "thumb_opp_min_deg",
                                   "wrap_fingers") if w.get(k) is not None}
        if "wrap_fingers" in extra:
            extra["wrap_fingers"] = tuple(extra["wrap_fingers"])
        self.plan = cached_plan(subject, body, cone, h_palm=w["h"], tilt_deg=w["tilt"], thumb_az_deg=w["thumb_az"],
                                thumb_z=(tuple(w["thumb_z"]) if w.get("thumb_z") is not None else None),
                                table_clear=w.get("table_clear", 0.015), **extra)
        pos_c, R_c = self.plan.T_hand
        Rz = _ex([0.0, 0.0, math.radians(c["az"])])
        R_up = level(R_cup)
        R = R_up @ Rz @ R_c
        pos = p_cup + R_up @ (Rz @ pos_c) + np.array([0.0, 0.0, w.get("arrive_up", 0.0)])
        direction = -R[:, 2]                              # the palm normal (hand -z), into the glass
        a_deg = float(w.get("approach_deg", 0.0))         # oblique approach: toward the fingers' direction (hand -x),
        if a_deg:                                          # so the glass enters the C between the thumb and the fingers
            direction = math.cos(math.radians(a_deg)) * direction + math.sin(math.radians(a_deg)) * (-R[:, 0])
            direction /= np.linalg.norm(direction)
        final = pos + w["press"] * direction
        pre = pos - w["standoff"] * direction + np.array([0.0, 0.0, w.get("approach_dz", 0.0)])   # a slight descent:
        # the hand's ulnar edge rides 10-15 mm above the table in this grasp and drags on it if it slides in level
        return SimpleNamespace(pre_pos=pre, pos=final, R=R, direction=direction, distance=float(np.linalg.norm(final - pre)),
                               contact_pos=pos, above=None, info={"n_out": -direction, "plan": self.plan.report})

    def replan_close(self, t: float) -> None:
        """Restart the closure at t (the palm just made contact): the hand targets follow hand_shape from 0 at t."""
        T_close = self.t_closed - self.t_close
        self.t_close, self.t_closed = t, t + T_close
        self.waiting_palm = False
        self.hand_fn = lambda tt: self.hand_shape((tt - t) / T_close)

    def kin_wrist(self) -> tuple[np.ndarray, np.ndarray]:
        """FK of the commanded arm targets (the rest of the body as measured)."""
        self.kin.sync(self.obs["mj_qpos"])
        self.kin.set(ARM, self.tgt[[self.idx[n] for n in ARM]])
        return self.kin.body("RightHand")

    def capture(self, t: float) -> None:
        """The grasp is on: from now on the wrist follows the planned CUP motion (rigidly, from the commanded wrist
        pose at this instant); the cup's pose error is integrated into the wrist command."""
        p_c, R_c = self.cup_pose()
        self.ctrack = PoseTrack(p_c, R_c)
        self.cap_cup = (p_c.copy(), R_c.copy())
        self.R_up = level(R_c)          # every later cup target is level (or tilted from level) with this heading
        self.cap_wrist = self.wrist_cmd
        self.off_p[:] = 0.0
        self.off_R[:] = 0.0
        self.integrate = "cup"

    def plan_lift(self, t: float) -> float:
        c = self.cfg
        p0, R0 = self.ctrack.p_end, self.ctrack.R_end
        lift = 0.03 if self.short else c["lift"]
        return self.ctrack.add(t, self.jd(c["lift_T"]), p=p0 + np.array([0.0, -c["lift_back"] * (not self.short), lift]),
                               R=self.R_up, label="lift")

    def tilt_pose(self, p_base, R, deg) -> tuple[np.ndarray, np.ndarray]:
        """The cup pose rotated by deg about the world x axis through its mid-height point (top toward -y)."""
        Rt = _rx(deg)
        mid = p_base + R @ np.array([0.0, 0.0, 0.5 * self.rim_z])
        return mid + Rt @ (p_base - mid), Rt @ R

    # ---- control --------------------------------------------------------------------------------------------------
    def act(self, obs: dict):
        self.obs = obs
        if self.done:
            return None
        t = float(obs["t"])
        c = self.cfg
        if self.stage == "wait":
            if t >= c["t_react"]:
                self.mark("reach")
                self.plan_reach(t)
                self.stiff[STIFF.index("R_arm")] = c["arm_stiff_close"]
                self.seek = 0.0
                self.q_arm = self.tgt[[self.idx[n] for n in ARM]].copy()
        if self.stage == "reach" and t >= self.t_close:
            # grasp "wrap": palm first. The fingers stay open until the palm presses the glass (palm_min) while the
            # arm keeps seeking in (palm_seek), at most wait_palm s; the closure then restarts from that instant.
            palm_ok = c["grasp"] != "wrap" or self.seek_force() >= c["palm_min"] \
                or t >= self.t_close + c["wrap"]["wait_palm"]
            if palm_ok:
                if c["grasp"] == "wrap" and t > self.t_close:
                    self.replan_close(t)
                self.mark("close")
                self.stiff[STIFF.index("R_arm")] = c["arm_stiff_close"]
                self.set_grip(c["grip"], c["grip_thumb"], c["grip_little"])
            else:
                self.waiting_palm = True
        if self.stage == "close" and t >= self.t_close + c["lift_from"] * (self.t_closed - self.t_close):
            if self.grasped() or t >= self.t_closed + c["lift_wait"]:
                self.mark("lift" if self.grasped() else "lift_nograsp")
                gth = (c.get("wrap") or {}).get("grip_thumb_hold") if c.get("grasp") == "wrap" else None
                if gth is not None:            # wrap: the thumb closes at grip_thumb (it has to move itself against
                    self.set_grip(c["grip"], gth, c["grip_little"])   # the rim) and holds at grip_thumb_hold
                self.capture(t)
                self.t_lift_end = self.plan_lift(t)
                self.stiff[STIFF.index("R_arm")] = c["arm_stiff"]
        if self.stage.startswith("lift") and t >= self.t_lift_end:
            self.mark("hold")
        hold_T = 1.0 if self.short else c["hold_T"]
        if self.stage == "hold" and t >= self.t_stage + hold_T:
            if self.short or c["stop_after"] == "hold":
                self.done = True
                return None
            self.mark("carry")
            p0, R0 = self.ctrack.p_end, self.ctrack.R_end
            T = self.jd(c["carry_T"])
            pm = np.array(c["mouth_cup"], float)
            R_yaw = _ex([0.0, 0.0, math.radians(c["yaw_deg"])]) @ self.R_up
            self.ctrack.add(t, T, p=pm, R=R_yaw, label="carry")
            pt, Rt = self.tilt_pose(pm, R_yaw, c["tilt_deg"])
            self.t_tilt_end = self.ctrack.add(t + c["tilt_at"] * T, self.jd(c["tilt_T"]), p=pt, R=Rt, label="tilt")
        if self.stage == "carry" and t >= self.t_tilt_end + c["tilt_hold"]:
            self.mark("return")
            R_up = self.R_up
            spot = self.cap_cup[0] + np.array([0.0, 0.0, c["back_dz"]])
            self.ctrack.add(t, self.jd(c["back_T"]), p=spot, label="back")      # down and away first ...
            pb, Rb = self.ctrack.p_end, self.ctrack.R_end
            self.ctrack.add(t + self.jd(c["untilt_lag"]), self.jd(c["untilt_T"]), R=R_up, label="untilt")   # ... upright
            # (upright with the cup still near the mouth needs the wrist past its radial-deviation limit)
            td = t + self.jd(c["down_lag"])
            self.t_down = td
            self.t_down_end = self.ctrack.add(td, self.jd(c["down_T"]),
                                              p=self.cap_cup[0] + np.array([0.0, 0.0, c["down_dz"]]), R=R_up, label="down")
        if self.stage == "return":
            p_c, _ = self.cup_pose()
            vz = abs(float(self.obs["obj_vel"][self.objs.index("cup")][2]))
            if t >= self.t_down and p_c[2] - self.table_z < 0.004:
                self.integrate = "frozen"
            if (t >= self.t_down and p_c[2] - self.table_z < 0.003 and vz < 0.03) or t >= self.t_down_end + 0.5:
                self.mark("release")
                self.plan_release(t)
        if self.stage == "release" and t >= self.t_end:
            self.done = True
            return None
        self.update_arm(t)
        if self.hand_fn is not None:
            q = self.hand_shape(0.0) if getattr(self, "waiting_palm", False) and self.stage == "reach" else self.hand_fn(t)
            if c["grip_reg"] not in (None, False) and (self.stage in ("hold", "carry", "return") or
                                                        (c["grip_reg"].get("mode") == "skill" and
                                                         self.stage in ("lift", "lift_nograsp", "release"))):
                q = self.regulate_grip(t, q)
            self.set_hand(q)
        self.trace.append({"t": t, "stage": self.stage, "off": self.off_p.tolist(), "offR": self.off_R.tolist(),
                           **({"alpha": self.reg["alpha"], "goal_ratio": self.reg["ratio"],
                               "effort_scale": self.reg.get("beta", 1.0)} if self.reg else {})})
        return {"targets": self.tgt.copy(), "stiffness": self.stiff.copy(), "grip": self.grip.copy()}

    def measured_hand(self) -> dict:
        """Actuator lengths (joint angles / curl tendon lengths) of the right hand as measured now."""
        import mujoco
        k = self.kin
        k.sync(self.obs["mj_qpos"])
        mujoco.mj_tendon(k.m, k.d)
        mujoco.mj_transmission(k.m, k.d)
        return {n: float(k.d.actuator_length[i]) for i, n in enumerate(self.names)
                if n.startswith("R_") and ("thumb" in n or any(f in n for f in ("index", "middle", "ring", "little")))}

    def regulate_grip(self, t: float, q_closed: dict) -> dict:
        """Closed-loop grip regulation toward human grip levels (cfg grip_reg). Once held (hold start + `start` s), the
        hand's PD targets become q_contact + alpha * (q_closed - q_contact), q_contact = the hand as measured then:
        alpha = 1 is the planned closure (PD drives past contact up to the effort-scaled caps), alpha = 0 targets the
        contact posture itself (only the residual pull holds the glass). alpha decays (rate k_down/s) while the total
        hand normal force exceeds `ratio` x the slip limit (load / mu). If the glass then moves in the palm frame by
        more than slip_mm / slip_deg from where it was when the regulation started (the threshold grows by that much
        after each event), alpha steps back up by `bump` and stops decaying: it stays at the lowest closure that
        held. The arm's approach press is relaxed at the same time (relax_press): the commanded wrist moves back
        along the palm normal to where the wrist actually is, so the arm stops pushing the palm into the glass."""
        c = {**GRIP_REG_DEFAULTS, **(self.cfg["grip_reg"] or {})}
        if c["mode"] == "skill":
            return self.regulate_grip_skill(t, q_closed, c)
        t_hold = next((te for te, n in self.events if n == "hold"), None)
        if t_hold is None or t < t_hold + c["start"]:
            return q_closed
        p_h, R_h = self.link("RightHand")
        p_c, R_c = self.cup_pose()
        rel_p, rel_R = R_h.T @ (p_c - p_h), R_h.T @ R_c
        if self.reg is None:
            q_contact = self.measured_hand()
            n_palm = -R_h[:, 2]                                          # palm normal, into the glass
            press = float((self.wrist_cmd[0] - p_h) @ n_palm)
            self.reg = {"alpha": 1.0, "ratio": float(c["ratio"]), "q_contact": q_contact, "t0": t,
                        "press": press, "n": n_palm, "slip_events": 0}
        r = self.reg
        if "ref" not in r:
            r["ref"] = (rel_p.copy(), rel_R.copy())
        slip_mm = float(np.linalg.norm(rel_p - r["ref"][0])) * 1e3
        slip_deg = math.degrees(float(np.linalg.norm(_rv(r["ref"][1].T @ rel_R))))
        r["slip_max"] = max(r.get("slip_max", 0.0), slip_mm)
        F = float(sum(self.forces().values()))
        F_goal = r["ratio"] * c["load_N"] / c["mu"]
        if c["mode"] == "effort":
            r.setdefault("hist", []).append((t, rel_p.copy(), rel_R.copy()))
            r.setdefault("t_step", t)
            r.setdefault("beta", 1.0)
            r.setdefault("beta_prev", 1.0)
            r.setdefault("prev", 1.0)
            if not r.get("latched") and t >= r["t_step"] + c["dwell"] + c["window"]:
                h = [x for x in r["hist"] if x[0] >= t - c["window"]]
                v = float(np.linalg.norm(h[-1][1] - h[0][1])) * 1e3 / c["window"]
                w = math.degrees(float(np.linalg.norm(_rv(h[0][2].T @ h[-1][2])))) / c["window"]
                if v > c["creep_mm_s"] or w > c["creep_deg_s"]:
                    r["beta"], r["alpha"], r["latched"] = r["beta_prev"], r["prev"], True    # back one step
                    r["slip_events"] += 1
                elif F > F_goal:
                    g0 = self.cfg["grip"]
                    nb = r["beta"] * c["effort_step"]
                    r["beta_prev"], r["prev"] = r["beta"], r["alpha"]
                    if nb * g0 >= c["effort_min"]:
                        r["beta"] = nb
                    elif r["alpha"] > c["alpha_min"] + 1e-6:
                        # effort at its floor: then the closure depth (alpha, as mode "step"): the pads' springs
                        # and the thumb wedged against the fingers keep pressing at a low effort (SMPL-X: thumb
                        # 20 N against index-ring 18 N at 1.2 % effort)
                        r["alpha"] = max(c["alpha_min"], r["alpha"] * c["step"] if r["alpha"] > 0.02 else 0.0)
                r["t_step"] = t                                   # next evaluation after dwell + window
                r["hist"] = [x for x in r["hist"] if x[0] >= t - c["window"] - 0.05]
            b = r["beta"]
            self.set_grip(self.cfg["grip"] * b, self.cfg["grip_thumb"] * b, self.cfg["grip_little"] * b)
        elif c["mode"] == "track":
            r.setdefault("hist", []).append((t, rel_p.copy(), rel_R.copy()))
            r.setdefault("beta", 1.0)
            r.setdefault("t_slip", -1.0)
            # the glass's inertial load: |dv/dt| low-passed (a_tau), from the observed glass velocity
            v = np.asarray(self.obs["obj_vel"][self.objs.index("cup")][:3], float)
            a = 0.0 if self.v_prev is None else float(np.linalg.norm(v - self.v_prev)) / self.dt
            self.v_prev = v.copy()
            self.a_filt += (self.dt / max(c["a_tau"], self.dt)) * (a - self.a_filt)
            load = c["load_N"] * (1.0 + min(self.a_filt, 9.81) / 9.81)
            mu_eff = self.contact_mu()
            F_goal = r["ratio"] * load / max(mu_eff, 0.2)
            r["F_goal"] = F_goal
            r["mu_eff"] = mu_eff
            if F > 0.2:
                r["beta"] = float(np.clip(r["beta"] * math.exp(c["k_track"] * self.dt * math.log(F_goal / F)),
                                          c["e_min"] / max(self.cfg["grip"], 1e-6), c["e_max"] / max(self.cfg["grip"], 1e-6)))
            h = [x for x in r["hist"] if x[0] >= t - c["window"]]
            if len(h) > 2 and t > r["t_slip"] + c["window"]:
                dp = float(np.linalg.norm(h[-1][1] - h[0][1])) * 1e3
                if dp > c["slip_mm"]:
                    r["beta"] *= c["bump_track"]
                    r["ratio"] *= 1.2
                    r["slip_events"] += 1
                    r["t_slip"] = t
            r["hist"] = [x for x in r["hist"] if x[0] >= t - c["window"] - 0.05]
            b = r["beta"]
            self.set_grip(self.cfg["grip"] * b, self.cfg["grip_thumb"] * b, self.cfg["grip_little"] * b)
            r["alpha"] = 1.0
            if c["relax_press"] and r["press"] > 0:
                s = mj((t - r["t0"]) / c["relax_T"])
                self.off_relax = -s * r["press"] * r["n"]
            return q_closed
        elif c["mode"] == "step":
            # step alpha down (x step), let the grasp settle for `dwell` s, then measure the creep in the palm frame over
            # `window` s: below creep_mm_s / creep_deg_s -> accept and step again (while above the force goal); else go
            # back to the previous alpha and stay there (the settling displacement itself is allowed)
            r.setdefault("hist", []).append((t, rel_p.copy(), rel_R.copy()))
            r.setdefault("t_step", t)
            r.setdefault("prev", 1.0)
            if not r.get("latched") and t >= r["t_step"] + c["dwell"] + c["window"]:
                h = [x for x in r["hist"] if x[0] >= t - c["window"]]
                v = float(np.linalg.norm(h[-1][1] - h[0][1])) * 1e3 / c["window"]
                w = math.degrees(float(np.linalg.norm(_rv(h[0][2].T @ h[-1][2])))) / c["window"]
                if v > c["creep_mm_s"] or w > c["creep_deg_s"]:
                    r["alpha"], r["latched"] = r["prev"], True
                    r["slip_events"] += 1
                elif F > F_goal and r["alpha"] > c["alpha_min"] + 1e-6:
                    r["prev"] = r["alpha"]
                    r["alpha"] = max(c["alpha_min"], r["alpha"] * c["step"] if r["alpha"] > 0.02 else 0.0)
                    r["t_step"] = t
                r["hist"] = [x for x in r["hist"] if x[0] >= t - c["window"] - 0.05]
        elif slip_mm > c["slip_mm"] * (1 + r["slip_events"]) or slip_deg > c["slip_deg"] * (1 + r["slip_events"]):
            # slipped: step the closure back up and stop lowering it (latched at the lowest level that held)
            r["alpha"] = min(1.0, r["alpha"] + c["bump"])
            r["slip_events"] += 1
            r["latched"] = True
        elif not r.get("latched") and F > F_goal:
            r["alpha"] = max(c["alpha_min"], r["alpha"] * math.exp(-c["k_down"] * self.dt))
        if c["relax_press"] and r["press"] > 0:
            s = mj((t - r["t0"]) / c["relax_T"])
            self.off_relax = -s * r["press"] * r["n"]
        a = r["alpha"]
        qc = r["q_contact"]
        return {k: (qc[k] + a * (v - qc[k]) if k in qc else v) for k, v in q_closed.items()}

    def regulate_grip_skill(self, t: float, q_closed: dict, c: dict) -> dict:
        """Grip regulation by hoigenbench.skills.grip.GripRegulator (mode "skill"): from the lift event on, the grip
        channels track ratio x load / mu with the planned glass acceleration fed forward (anticipation), a 70 ms slip
        reflex, and the target depth alpha past the measured contact posture when the channels reach their floor; the
        release hands over to the regulator's ramp. load mass = cup + water from the scene constants."""
        from hoigenbench.skills.grip import GripRegulator, GripSpec
        t_lift = next((te for te, n in self.events if n in ("lift", "lift_nograsp")), None)
        if t_lift is None or t < t_lift + c["start"]:
            return q_closed
        if self.reg is None:
            spec = GripSpec(obj="cup", side="R", mass_kg=float(c["load_N"]) / 9.81, ratio=float(c["ratio"]),
                            mu_rigid=float(c["mu"]), **{k: c[k] for k in ("k_track", "lead_s", "slip_mm_s", "reflex_gain",
                                                                           "reflex_latency_s", "a_tau", "alpha_min") if k in c})
            self.skill = GripRegulator(self.info, spec)
            self.reg = {"alpha": 1.0, "ratio": float(c["ratio"]), "q_contact": self.measured_hand(), "t0": t,
                        "press": 0.0, "slip_events": 0, "beta": 1.0}
        r = self.reg
        # anticipation: the planned glass acceleration from the planned glass trajectory (second difference)
        a_planned = None
        if self.ctrack is not None and self.stage in ("lift", "lift_nograsp", "hold", "carry", "return"):
            h = 1.0 / 60.0
            tl = t + c.get("lead_s", 0.08)
            p0, p1, p2 = (self.ctrack.at(tl - h)[0], self.ctrack.at(tl)[0], self.ctrack.at(tl + h)[0])
            a_planned = (p2 - 2.0 * p1 + p0) / (h * h)
        if self.stage == "release" and not self.skill.t_release:
            self.skill.release(t)
        cmd = self.skill.update(self.obs, self.grip, a_planned=a_planned, t=t)
        self.grip[:] = cmd.grip
        r["alpha"] = cmd.alpha
        r["beta"] = self.skill.beta
        r["ratio"] = self.skill.ratio
        r["slip_events"] = self.skill.n_reflex
        r["skill_diag"] = {k: v for k, v in cmd.diag.items() if k != "per_link"}
        if self.stage == "release":        # the opening targets as planned; only the efforts ramp down
            return q_closed
        a = cmd.alpha
        qc = r["q_contact"]
        return {k: (qc[k] + a * (v - qc[k]) if k in qc else v) for k, v in q_closed.items()}

    def contact_mu(self) -> float:
        """Load-weighted friction of the hand's contacts on the glass now: contact_model.mu_load(F) for the fingertip
        pads (the v3 pads' load-dependent friction; pads.effective_mu is the exact per-step value, the observation
        carries entity forces only), 1.0 for the palm, its pads and the rigid phalanges."""
        from hoigenbench.sim.contact_model import mu_load
        num = den = 0.0
        for c in self.obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if b == "cup" and a.startswith("RightHand"):
                    F = float(c["force"])
                    tip = a.endswith(("Index4", "Middle4", "Ring4", "Pinky4", "Thumb3"))
                    num += (mu_load(F) if tip else 1.0) * F
                    den += F
        return num / den if den > 0 else 1.0

    def plan_release(self, t: float) -> None:
        c = self.cfg
        T_open = self.jd(c["release_T"])
        q_closed = self.hand_shape(1.0)

        # start from what the hand is commanded now (grip regulation may hold it short of the planned closure)
        off = {k: float(self.tgt[self.idx[k]]) - v for k, v in q_closed.items() if k in self.idx}

        w_rad = math.radians(float((c.get("wrap") or {}).get("release_radial_deg", 25.0))) if c.get("grasp") == "wrap" else 0.0

        def hand(tt):    # fingers open first (close 1 -> 0.4), then the thumb back along its path (0.4 -> 0)
            u = (tt - t) / T_open
            q = self.hand_shape(1.0 - u) if tt > t else dict(q_closed)
            w = 1.0 - mj(u)
            out = {k: v + w * off.get(k, 0.0) for k, v in q.items()}
            if w_rad and "R_thumb_cmc_flex" in out:
                # wrap, release: the "c" preshape keeps the thumb's CMC where it closed, so retracing the closure only
                # extends the MCP / IP and the proximal phalanx keeps pinching the glass against the palm (seed 4 of
                # the 2026-11-13 night carried the released glass away, 8 N each side): the thumb also swings up and
                # away by release_radial_deg of radial abduction (less CMC flexion). Less palmar abduction was tried
                # first and made it worse on every seed: that brings the thumb back toward the palm, i.e. into the glass
                i = self.idx.get("R_thumb_cmc_flex")
                lo_ = self.lo[i] + math.radians(END_MARGIN_DEG) if i is not None else -1e9
                out["R_thumb_cmc_flex"] = float(max(lo_, out["R_thumb_cmc_flex"] - mj(min(1.0, u)) * w_rad))
            return out
        self.hand_fn = hand
        g0 = self.grip.copy()
        self.grip_ramp = (t, T_open, g0)
        p_w, R_w = self.wrist_cmd
        self.track = PoseTrack(p_w, R_w)
        n_out = self.ap.info["n_out"]
        tw = t + self.jd(c["withdraw_lag"])
        self.track.add(tw, self.jd(c["withdraw_T"]), p=p_w + c["withdraw"][0] * n_out + np.array([0, 0, c["withdraw"][1]]),
                       label="withdraw")
        self.t_end = self.track.add(tw + self.jd(c["park_lag"]), self.jd(c["park_T"]), p=np.array(c["park"], float),
                                    label="park") + c["end_hold"]
        self.integrate = "off"
        self.stiff[STIFF.index("R_arm")] = 1.0

    def update_arm(self, t: float) -> None:
        c = self.cfg
        if self.track is None and self.ctrack is None:
            return
        if self.stage in ("reach", "close", "release") or self.ctrack is None or self.stage == "release":
            p_d, R_d = self.track.at(t)
            if self.integrate != "off" or self.stage == "reach":
                pm, Rm = self.link("RightHand")
                F = self.forces()
                quiet = self.track.speed(t) < 0.04 and sum(F.values()) < 0.2 and self.stage == "reach"
                if quiet:
                    self.off_p = np.clip(self.off_p + c["ki_reach"] * self.dt * (p_d - pm), -c["off_max"], c["off_max"])
                seeking = self.stage == "close" or (self.stage == "reach" and t >= self.t_close)
                if seeking and c["palm_seek"] > 0 and self.seek_force(F) < c["palm_min"]:
                    self.seek = min(c["palm_seek"], self.seek + c["seek_rate"] * self.dt)
            p_cmd, R_cmd = p_d + self.off_p + getattr(self, "seek", 0.0) * self.ap.direction, R_d
        else:
            pc_d, Rc_d = self.ctrack.at(t)
            p0c, R0c = self.cap_cup
            dR = Rc_d @ R0c.T
            pw0, Rw0 = self.cap_wrist
            p_d = pc_d + dR @ (pw0 - p0c)
            R_d = dR @ Rw0
            if self.integrate == "cup" and self.ik_err < 0.005:
                pc, Rc = self.cup_pose()
                self.off_p = np.clip(self.off_p + c["ki_hold"] * self.dt * (pc_d - pc), -c["off_max"], c["off_max"])
                w = self.off_R + c["ki_hold"] * self.dt * _rv(Rc_d @ Rc.T)
                n = np.linalg.norm(w)
                self.off_R = w if n <= c["offR_max"] else w * c["offR_max"] / n
            p_cmd, R_cmd = p_d + self.off_p + self.off_relax, _ex(self.off_R) @ R_d
        self.wrist_cmd = (p_cmd.copy(), R_cmd.copy())
        # IK warm-started from the previous solution
        k = self.kin
        k.sync(self.obs["mj_qpos"])
        k.set(ARM, self.q_arm)
        self.ik_err = k.ik("RightHand", p_cmd, R_cmd, ARM, q_nom=self.q_arm, w_rot=c["w_rot"], w_nom=1e-4,
                           iters=c["ik_iters"], margin=math.radians(2.0))
        self.q_arm = k.get(ARM)
        for n, v in zip(ARM, self.q_arm):
            i = self.idx[n]
            self.tgt[i] = np.clip(v, self.lo[i], self.hi[i])
        if self.stage == "release" and not ((c.get("grip_reg") or {}).get("mode") == "skill" if isinstance(c.get("grip_reg"), dict) else False):
            t0, T, g0 = self.grip_ramp
            s = mj((t - t0) / T)
            self.grip = g0 + s * (np.where(np.arange(10) < 5, 0.15, g0) - g0)


# =====================================================================================================================
# one run: simulate, measure, record
# =====================================================================================================================
SIDE_CAM = dict(azimuth=-145.0, elevation=-12.0, distance=0.95, lookat=(0.08, -0.06, 0.93))   # 3/4 front-right view
THUMB_JOINTS = ("R_thumb_cmc_flex", "R_thumb_cmc_abd", "R_thumb_cmc_opp", "R_thumb_mcp_flex", "R_thumb_ip_flex")
# Humans hold an object with a grip force a "safety margin" above the minimum that prevents slip (Westling & Johansson
# 1984, Exp Brain Res 53:277-284, doi 10.1007/BF00238156; Johansson & Westling 1984, Exp Brain Res 56:550-564); reviews
# put the margin at ~20-50 % of the grip force in healthy adults, i.e. grip / slip limit ~1.25-2.
HUMAN_GRIP_OVER_SLIP = (1.3, 2.0)


def reg_tag(grip_reg) -> str:
    """Result-folder tag of a grip-regulation setting: '' (none), 'greg' (mode step), 'geff' (mode effort), 'gtrk'
    (mode track)."""
    if grip_reg in (None, False):
        return ""
    mode = grip_reg.get("mode") if isinstance(grip_reg, dict) else "step"
    return {"effort": "geff", "track": "gtrk", "skill": "gskl"}.get(mode, "greg")


def run_tag(cfg: dict) -> str:
    """Result-folder tag of a controller cfg: the grasp ('wrap') and the grip regulation, joined by '_'."""
    parts = ([cfg["grasp"]] if cfg.get("grasp", "library") != "library" else []) + \
            ([reg_tag(cfg.get("grip_reg"))] if cfg.get("grip_reg") not in (None, False) else [])
    return "_".join(parts)


def run_dir(variant: str, noslip: int, seed: int, root: Path | None = None, tag: str = "",
            subject: str | dict | None = None, body_extra: dict | None = None) -> Path:
    root = results_root(subject) if root is None else root
    return Path(root) / (f"{DIR_NAME.get(variant, variant)}{body_suffix(body_extra)}_ns{int(noslip)}"
                         f"{'_' + tag if tag else ''}") / str(int(seed))


def seed_perturbation(seed: int, cup_dxy: float = 0.01) -> dict:
    """Seed -> cup position offset (uniform +-cup_dxy on x and y) and the policy's timing jitter (+-5 %)."""
    rng = np.random.default_rng(1000 + int(seed))
    dx, dy = rng.uniform(-cup_dxy, cup_dxy, 2)
    return {"cup_xy": (CUP_XY[0] + float(dx), CUP_XY[1] + float(dy)), "jitter": 0.05, "dxy_mm": (round(dx * 1e3, 2),
                                                                                                round(dy * 1e3, 2))}


def _seg_maps(model, scene) -> tuple[np.ndarray, int, np.ndarray]:
    """geom -> hand segment index (-1 = not right hand), cup body id, geom is a pad sphere."""
    seg_names = list(HAND_LINK)
    link_seg = {l: i for i, s in enumerate(seg_names) for l in HAND_LINK[s]}
    ents = scene.entities
    g_seg = np.full(model.ngeom, -1, np.int64)
    for g in range(model.ngeom):
        e = int(scene.geom_entity[g])
        if e >= 0 and ents[e] in link_seg:
            g_seg[g] = link_seg[ents[e]]
    import mujoco
    pad = np.array(["_pad" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or "")
                    for g in range(model.ngeom)])
    return g_seg, int(model.body("cup").id), pad


def run_one(variant: str = "v2", noslip: int = 10, seed: int = 0, out: Path | None = None, video: bool = False,
            record: bool = True, short: bool = False, n_water: int | None = None, cfg: dict | None = None,
            max_t: float = 40.0, settle_s: float = 0.5, traj: bool = True, log=print,
            subject: str | dict | None = None, cup_params: dict | None = None, body_extra: dict | None = None) -> dict:
    """Simulate one cup-of-water run and write metrics.json (+ traj.npz, bundle/, video_*.mp4, keyframe_*.png).
    body_extra: task.yaml body keys on top of the variant's preset (`--body KEY=VALUE`, e.g. {"impedance": "v4"}).
    Besides the static no-glue audit before the run, a runtime guard checks every step that nothing applies a
    force to the glass or its water (data.xfrc_applied / qfrc_applied on their bodies / dofs) and, at the end, that
    the parameters that could hold the glass are unchanged since the audit (model_fingerprint)."""
    import mujoco
    from hoigenbench.sim.env import Env, SimulationError
    from hoigenbench.agents.reference import grasps as G
    out = Path(out) if out is not None else run_dir(variant, noslip, seed, subject=subject, body_extra=body_extra)
    out.mkdir(parents=True, exist_ok=True)
    pert = seed_perturbation(seed)
    wall0 = time.perf_counter()
    # The scene is always built with drink_water's noslip 10 (scene.py refuses contact v3 without it, and the settled
    # initial state is then identical for both settings); noslip 0 is set on the compiled model before the run.
    task, ov, sc = build(variant, 10, subject=subject, cup_xy=pert["cup_xy"], n_water=n_water, cup_params=cup_params,
                         body_extra=body_extra)
    env = Env(task, scene=sc, workdir=out)
    m, d = env.model, env.data
    m.opt.noslip_iterations = int(noslip)
    aud = audit(m, env)
    if not aud["ok"]:
        raise RuntimeError("no-glue audit failed: " + "; ".join(aud["violations"]))
    g_bodies, g_dofs, g_geoms = _guard_ids(m, sc)            # runtime guard
    fp_audit = model_fingerprint(m, g_bodies, g_geoms)
    guard = {"steps": 0, "force_steps": 0, "first_force_t": None}
    obs = env.reset()
    cup_c0 = sc.constants["objects"]["cup"]
    n_p0 = len(sc.particle_body)
    mu0 = float(aud["hand_cup_contact"]["mu_sliding"])
    cfg = {**BODY_CFG.get(variant, {}), **BODY_CFG.get(f"{subject_key(subject)}:{variant}", {}), **(cfg or {})}
    load0 = (float(cup_c0["mass"]) + n_p0 * P.PARTICLE_DEFAULTS["density_water"] * V_P) * 9.81
    cfg["_body"], cfg["_subject"], cfg["_load_N"] = (resolved_body(variant, body_extra),
                                                     SUBJECTS[subject_key(subject)]["subject"], load0)
    cfg["wrap"] = {**CFG["wrap"], **(cfg.get("wrap") or {})}
    if cfg.get("grasp") == "wrap":                 # the wrap's own closure time, thumb effort and palm seek unless given
        for k in ("close_T", "grip", "grip_little", "grip_thumb", "palm_seek", "seek_rate", "palm_min"):
            if cfg["wrap"].get(k) is not None:
                cfg.setdefault(k, cfg["wrap"][k])
    if cfg.get("grip_reg") not in (None, False):
        gr = cfg["grip_reg"] if isinstance(cfg["grip_reg"], dict) else {}
        if gr.get("mode") == "skill":
            gr = {**SKILL_DEFAULTS, **gr}
        cfg["grip_reg"] = {**GRIP_REG_DEFAULTS, **gr,
                           "mu": mu0, "load_N": load0}
    pol = CupPolicy(env.info, cfg, seed=seed, jitter=pert["jitter"], short=short)
    g_seg, cup_b, g_pad = _seg_maps(m, sc)
    seg_names = list(HAND_LINK)
    objs, links, jn = env.info["object_names"], env.info["link_names"], env.info["joint_names"]
    ci, hi = objs.index("cup"), links.index("RightHand")
    th_idx = [jn.index(j) for j in THUMB_JOINTS]
    th_rng = np.degrees(np.array([m.jnt_range[m.joint(j).id] for j in THUMB_JOINTS]))     # this hand's own limits
    from hoigenbench.sim.pads import effective_mu as _eff_mu
    body_name_of_geom = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
    hold_map: dict[str, float] = {}
    hold_map_n = [0]
    cup_c = sc.constants["objects"]["cup"]
    prof = np.array(cup_c["interior_profile"], float)
    r_p = float(P.PARTICLE_DEFAULTS["radius"])
    prof_tol = [[prof[0, 0] - r_p, prof[0, 1] + 0.001], [prof[1, 0] + r_p, prof[1, 1] + 0.001]]
    n_p = len(sc.particle_body)
    m_p = P.PARTICLE_DEFAULTS["density_water"] * V_P
    mu = float(aud["hand_cup_contact"]["mu_sliding"])

    # recorder (the replay bundle) and renderers
    rec = None
    if record:
        try:
            from hoigenbench.viz.replay import Recorder
            rec = Recorder(m, d, joints=list(THUMB_JOINTS) + list(ARM), particle_bodies=sc.particle_body if n_p else [],
                           frame_body="cup" if n_p else None, contact_object=["cup"])
            rec.reset_baseline()
        except Exception as e:  # the viewer module is another workstream's; the run must not depend on it
            log(f"[cup] replay recorder unavailable ({type(e).__name__}: {e}); traj.npz only")
            rec = None
    selfpen = None
    if rec is None:
        try:
            from hoigenbench.viz.world import Metrics as _M
            selfpen = _M(SimpleNamespace(model=m, data=d))
            selfpen.reset_baseline()
        except Exception:
            selfpen = None
    ren, writer, side_cam = None, None, None
    kf_imgs: list[tuple[str, float, np.ndarray]] = []
    kf_plan: list[tuple[float, str]] = []
    if video:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from hoigenbench.report.render import Renderer, annotate
        import imageio.v2 as imageio
        ren = Renderer(m, 640, 480)
        side_cam = ren.free_camera(**SIDE_CAM)
        writer = imageio.get_writer(out / "video.mp4", fps=30.0, codec="libx264", quality=7, macro_block_size=8)

    def frame_img(label: str) -> np.ndarray:
        from hoigenbench.report.render import annotate
        a = annotate(ren.render(d, "hand_right"), label)
        b = annotate(ren.render(d, side_cam), f"{variant} noslip {noslip} seed {seed}", corner="tr")
        return np.concatenate([a, b], axis=1)

    rows: dict[str, list] = {k: [] for k in ("t", "cup_pos", "cup_R", "hand_pos", "hand_R", "seg_F", "seg_n", "pen_rigid",
                                             "pen_pad", "outside", "thumb", "stage_i", "cup_v", "slip_cap", "F_mj",
                                             "th_z_distal", "th_z_any", "th_F_rim", "th_az_distal")}
    rim_z = float(cup_c0["rim_z"])
    f6 = np.zeros(6)
    stages: list[str] = []
    tr_t, tr_q, tr_v, tr_c, tr_s, tr_g, tr_met = [], [], [], [], [], [], {}
    sim_wall, err, k = 0.0, None, 0
    done_at = None
    last_ev = 0

    def measure():
        R_c = quat_to_mat(obs["obj_quat"][ci])
        p_c = obs["obj_pos"][ci].copy()
        F = np.zeros(len(seg_names))
        z_dist, z_any, F_rim, az_dist = np.nan, np.nan, 0.0, np.nan   # thumb contacts in the glass frame (mm, deg)
        R_h_now = quat_to_mat(obs["link_quat"][hi])
        n_palm_c = R_c.T @ (-R_h_now[:, 2])                            # the palm normal (into the glass) in the glass frame
        az_palm = math.degrees(math.atan2(-n_palm_c[1], -n_palm_c[0]))   # azimuth of the palm's side of the glass
        for c in obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if b == "cup" and a in pol_links:
                    F[pol_links[a]] += float(c["force"])
                    if a.startswith("RightHandThumb"):
                        pt_c = R_c.T @ (np.asarray(c["point"], float) - p_c)
                        z_c = float(pt_c[2])
                        z_any = z_c if np.isnan(z_any) else min(z_any, z_c)
                        if a == "RightHandThumb3":
                            if np.isnan(z_dist) or z_c < z_dist:
                                z_dist = z_c
                                az_dist = (math.degrees(math.atan2(pt_c[1], pt_c[0])) - az_palm + 180.0) % 360.0 - 180.0
                        if z_c > rim_z - 0.008:
                            F_rim += float(c["force"])
        nseg = np.zeros(len(seg_names), np.int64)
        pr = pp = 0.0
        slip_cap = F_mj = 0.0
        in_hold = pol.stage in ("hold", "carry")
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for ga, gb in ((g1, g2), (g2, g1)):
                if g_seg[ga] >= 0 and int(m.geom_bodyid[gb]) == cup_b:
                    mujoco.mj_contactForce(m, d, i, f6)
                    fn = float(f6[0])
                    slip_cap += (_eff_mu(m, d, ga) if g_pad[ga] else float(m.geom_friction[ga, 0])) * fn
                    F_mj += fn
                    if in_hold:
                        bname = body_name_of_geom[ga].split("_")[0]
                        hold_map[bname] = hold_map.get(bname, 0.0) + fn
                    if c.dist < 0:
                        nseg[g_seg[ga]] += 1
                        if g_pad[ga]:
                            pp = max(pp, -float(c.dist))
                        else:
                            pr = max(pr, -float(c.dist))
        if in_hold:
            hold_map_n[0] += 1
        outside = 0
        if n_p:
            loc = (obs["particles"] - p_c) @ R_c
            outside = int((~inside_profile(loc, prof_tol)).sum())
        st = pol.stage
        if st not in stages:
            stages.append(st)
        rows["t"].append(float(obs["t"]))
        rows["cup_pos"].append(p_c)
        rows["cup_R"].append(R_c)
        rows["hand_pos"].append(obs["link_pos"][hi].copy())
        rows["hand_R"].append(quat_to_mat(obs["link_quat"][hi]))
        rows["seg_F"].append(F)
        rows["seg_n"].append(nseg)
        rows["pen_rigid"].append(pr)
        rows["pen_pad"].append(pp)
        rows["outside"].append(outside)
        rows["thumb"].append(obs["qpos"][th_idx].copy())
        rows["stage_i"].append(stages.index(st))
        rows["cup_v"].append(obs["obj_vel"][ci].copy())
        rows["slip_cap"].append(slip_cap)
        rows["F_mj"].append(F_mj)
        rows["th_z_distal"].append(z_dist)
        rows["th_z_any"].append(z_any)
        rows["th_F_rim"].append(F_rim)
        rows["th_az_distal"].append(az_dist)
        return F, outside

    pol_links = {l: i for i, s in enumerate(seg_names) for l in HAND_LINK[s]}
    measure()
    tpf = 2
    if rec is not None:
        rec.snap(obs["t"], {"spilled": 0, "grip_N": 0.0})
    while True:
        a = pol.act(obs)
        if a is None:
            if done_at is None:
                done_at = float(obs["t"])
                hold_a = {"targets": env.targets.copy(), "stiffness": env.stiffness.copy(), "grip": env.grip.copy()}
            if obs["t"] >= done_at + settle_s:
                break
            a = hold_a
        if len(pol.events) > last_ev:          # keyframes after phase events
            for t_ev, name in pol.events[last_ev:]:
                off = {"close": 0.0, "lift": 0.05, "hold": 1.5, "return": -0.3, "release": 0.0}.get(name)
                if off is not None:
                    kf_plan.append((t_ev + off, name if name != "return" else "tilted"))
            last_ev = len(pol.events)
        try:
            t0 = time.perf_counter()
            obs = env.step(a)
            sim_wall += time.perf_counter() - t0
        except SimulationError as e:
            err = str(e)
            break
        k += 1
        guard["steps"] += 1
        if (len(g_bodies) and np.any(d.xfrc_applied[g_bodies])) or (len(g_dofs) and np.any(d.qfrc_applied[g_dofs])):
            guard["force_steps"] += 1
            if guard["first_force_t"] is None:
                guard["first_force_t"] = float(d.time)
        F, outside = measure()
        if k % tpf == 0:
            if rec is not None:
                rec.snap(obs["t"], {"spilled": outside, "grip_N": float(F.sum()), "cup_tilt_deg":
                                    math.degrees(math.acos(min(1.0, rows["cup_R"][-1][2, 2])))})
            elif selfpen is not None and k % 6 == 0:
                mt = {**selfpen.penetration(), **selfpen.limits()}
                tr_met.setdefault("pen", []).append((mt["pen_checked"], mt["pen_excl_growth"], mt["limit_excess"]))
            if traj:
                tr_t.append(float(d.time))
                tr_q.append(d.qpos.astype(np.float32))
                tr_v.append(d.qvel.astype(np.float32))
                tr_c.append(d.ctrl.astype(np.float32))
                tr_s.append(env.stiffness.astype(np.float32))
                tr_g.append(env.grip.astype(np.float32))
                for key, val in (("spilled", outside), ("grip_N", float(F.sum()))):
                    tr_met.setdefault(key, []).append(val)
            if writer is not None:
                img = frame_img(f"t {obs['t']:5.2f} s  {pol.stage}")
                writer.append_data(img)
                while kf_plan and obs["t"] >= kf_plan[0][0]:
                    _, nm = kf_plan.pop(0)
                    kf_imgs.append((nm, float(obs["t"]), img))
        if obs["t"] > max_t:
            err = err or f"policy did not finish by t = {max_t} s (stage {pol.stage})"
            break
    if writer is not None:
        img = frame_img(f"t {obs['t']:5.2f} s  end")
        kf_imgs.append(("end", float(obs["t"]), img))
        writer.close()
    wall = time.perf_counter() - wall0
    T = np.asarray(rows["t"])
    sim_t = float(T[-1] - T[0]) if len(T) > 1 else 0.0

    # ---- metrics ------------------------------------------------------------------------------------------------
    ev = {name: t for t, name in pol.events}
    cup_p = np.asarray(rows["cup_pos"])
    cup_R = np.asarray(rows["cup_R"])
    hand_p = np.asarray(rows["hand_pos"])
    hand_R = np.asarray(rows["hand_R"])
    segF = np.asarray(rows["seg_F"])
    segN = np.asarray(rows["seg_n"])
    outside = np.asarray(rows["outside"])
    tilt = np.degrees(np.arccos(np.clip(cup_R[:, 2, 2], -1, 1)))
    z0 = float(cup_p[0, 2])

    def win(a_name, b_name, a_off=0.0, b_off=0.0):
        a = ev.get(a_name)
        b = ev.get(b_name, T[-1]) if b_name else T[-1]
        if a is None:
            return np.zeros(len(T), bool)
        return (T >= a + a_off) & (T <= b + b_off)

    lift_ev = "lift" if "lift" in ev else ("lift_nograsp" if "lift_nograsp" in ev else None)
    w_hold = win("hold", "carry")
    w_carry = win("carry", "return")
    w_held = win(lift_ev or "hold", "release", 0.3) if lift_ev else np.zeros(len(T), bool)
    w_hc = w_hold | w_carry

    def slip_stats(mask):
        idx = np.nonzero(mask)[0]
        if not len(idx):
            return None
        i0 = idx[0]
        p_rel = np.einsum("tji,tj->ti", hand_R[idx], cup_p[idx] - hand_p[idx])     # cup in the palm frame
        R_rel = np.einsum("tji,tjk->tik", hand_R[idx], cup_R[idx])
        dp = np.linalg.norm(p_rel - p_rel[0], axis=1) * 1e3
        da = np.array([math.degrees(np.linalg.norm(_rv(R_rel[0].T @ Rr))) for Rr in R_rel])
        return {"max_mm": round(float(dp.max()), 2), "end_mm": round(float(dp[-1]), 2), "max_deg": round(float(da.max()), 2),
                "end_deg": round(float(da[-1]), 2), "duration_s": round(float(T[idx[-1]] - T[i0]), 2)}

    n_inside_hold = (n_p - float(np.median(outside[w_hold]))) if w_hold.any() and n_p else n_p
    load_N = (float(cup_c["mass"]) + n_inside_hold * m_p) * 9.81
    grip = None
    if w_hold.any():
        Fh = segF[w_hold]
        tot = Fh.sum(axis=1)
        grip = {"total_N_mean": round(float(tot.mean()), 2), "total_N_min": round(float(tot.min()), 2),
                "per_segment_N_mean": {s: round(float(Fh[:, i].mean()), 2) for i, s in enumerate(seg_names)},
                "load_N": round(load_N, 3), "mu_hand_cup": mu, "slip_limit_grip_N": round(load_N / mu, 3),
                "grip_over_load": round(float(tot.mean()) / load_N, 2),
                "grip_over_slip_limit": round(float(tot.mean()) * mu / load_N, 2),
                "human_grip_over_slip_limit": list(HUMAN_GRIP_OVER_SLIP),
                "grip_effort": {"fingers": pol.cfg["grip"], "thumb": pol.cfg["grip_thumb"], "little": pol.cfg["grip_little"]}}
    if grip is not None:
        cap = np.asarray(rows["slip_cap"])                 # sum mu_i F_i with the pads' load-dependent mu (v3 pads)
        grip["grip_over_slip_limit_mu"] = round(float(cap[w_hold].mean()) / load_N, 2)
        grip["grip_over_slip_limit_mu_min_hold"] = round(float(cap[w_hold].min()) / load_N, 2)
        grip["mu_eff_hold"] = round(float(cap[w_hold].sum() / max(np.asarray(rows["F_mj"])[w_hold].sum(), 1e-9)), 3)
        grip["GF_over_LF"] = grip["grip_over_load"]       # the literature's grip / load (Flanagan & Wing 1997: 2.2-3.1)
        if w_carry.any():
            grip["grip_over_slip_limit_mu_carry"] = round(float(cap[w_carry].mean()) / load_N, 2)
        tot_map = sum(hold_map.values()) or 1.0
        grip["contact_map_hold"] = {k: {"N_mean": round(v / max(hold_map_n[0], 1), 2), "share": round(v / tot_map, 3)}
                                    for k, v in sorted(hold_map.items(), key=lambda kv: -kv[1])}
        ratio_t = segF.sum(axis=1) * mu / load_N
        by = {}
        for nm_, w_ in (("hold", w_hold), ("carry_tilt", w_carry), ("return", win("return", "release"))):
            if w_.any():
                by[nm_] = {"mean": round(float(ratio_t[w_].mean()), 2), "min": round(float(ratio_t[w_].min()), 2),
                           "max": round(float(ratio_t[w_].max()), 2)}
        grip["grip_over_slip_limit_by_phase"] = by
        if w_carry.any():
            grip["palm_N_carry_mean"] = round(float(segF[w_carry, 0].mean()), 2)
            grip["palm_on_frac_carry"] = round(float((segF[w_carry, 0] > 0.5).mean()), 3)
    if grip is not None:
        w_close = win("close", lift_ev or "hold")
        if w_close.any():
            Fc = segF[w_close]
            tc = T[w_close]
            i_pk = int(np.argmax(Fc.sum(axis=1)))
            grip["closure_peak_N"] = {**{s_: round(float(Fc[:, j].max()), 2) for j, s_ in enumerate(seg_names)},
                                      "total": round(float(Fc.sum(axis=1).max()), 2), "t_total_peak": round(float(tc[i_pk]), 2),
                                      "note": "per-segment and total normal force peaks between the close and lift events "
                                              "(60 Hz samples of the 2 ms contacts; a fingertip impact at dt 2 ms peaks ~3x "
                                              "its ground truth for the same impulse, dynamics agent 2026-11-13)"}
    contacts = None
    if w_hc.any():
        contacts = {s: {"mean": round(float(segN[w_hc, i].mean()), 2), "max": int(segN[w_hc, i].max())}
                    for i, s in enumerate(seg_names)}
        contacts["total_mean"] = round(float(segN[w_hc].sum(axis=1).mean()), 2)
    # thumb near its hard limits while grasping (close -> release)
    w_grasp = win("close", "release")
    th = np.degrees(np.asarray(rows["thumb"]))
    hard = th_rng                                           # the compiled hand's limits (grasps.THUMB_HARD is hand v2's)
    near = (th <= hard[:, 0] + G.END_MARGIN) | (th >= hard[:, 1] - G.END_MARGIN)
    margin_t = np.minimum(th - hard[:, 0], hard[:, 1] - th)
    env_pw = np.array([G.THUMB_ENVELOPES["power"][j[2:]] for j in THUMB_JOINTS])
    out_env = (th < env_pw[:, 0] - 1e-6) | (th > env_pw[:, 1] + 1e-6)
    thumb = None
    if w_grasp.any():
        thumb = {"frac_any_joint_near_limit": round(float(near[w_grasp].any(axis=1).mean()), 3),
                 "frac_two_joints_near_limit": round(float((near[w_grasp].sum(axis=1) >= 2).mean()), 3),
                 "frac_outside_power_envelope": round(float(out_env[w_grasp].any(axis=1).mean()), 3),
                 "near_limit_frac_per_joint": {j[8:]: round(float(near[w_grasp, i].mean()), 3) for i, j in enumerate(THUMB_JOINTS)},
                 "measured_deg_mean_hold": {j[8:]: round(float(th[w_hold, i].mean()), 1) for i, j in enumerate(THUMB_JOINTS)} if w_hold.any() else None,
                 "commanded_closed_deg": {j[8:]: round(math.degrees(v), 1) for j, v in pol.hand_shape(1.0).items()
                                          if j in THUMB_JOINTS} if hasattr(pol, "r_grasp") else None,
                 "commanded_comfort_ok": G.thumb_comfort(pol.hand_shape(1.0), gtype=1)[0] if hasattr(pol, "r_grasp") else None,
                 "end_margin_deg": G.END_MARGIN, "ranges_deg": {j[8:]: [round(float(x), 1) for x in hard[i]] for i, j in enumerate(THUMB_JOINTS)},
                 "margin_deg_min_hold": {j[8:]: round(float(margin_t[w_hold, i].min()), 1) for i, j in enumerate(THUMB_JOINTS)} if w_hold.any() else None,
                 "margin_deg_min_any_hold": round(float(margin_t[w_hold].min()), 1) if w_hold.any() else None,
                 "wrap_plan": (pol.plan.report if pol.plan is not None else None)}
        if w_hc.any():        # where the thumb touches the glass while it is held (mm above the base; rim at rim_z)
            zd = np.asarray(rows["th_z_distal"], float)[w_hc]
            za = np.asarray(rows["th_z_any"], float)[w_hc]
            fr = np.asarray(rows["th_F_rim"], float)[w_hc]
            Fth = segF[w_hc, seg_names.index("thumb")]
            azd = np.asarray(rows["th_az_distal"], float)[w_hc]
            thumb["contact_z_mm_hold"] = {
                "rim_z_mm": round(rim_z * 1e3, 1),
                "distal_az_from_palm_deg": round(float(np.nanmean(azd)), 1) if np.isfinite(azd).any() else None,
                "distal_mean": round(float(np.nanmean(zd)) * 1e3, 1) if np.isfinite(zd).any() else None,
                "distal_on_frac": round(float(np.isfinite(zd).mean()), 3),
                "lowest_mean": round(float(np.nanmean(za)) * 1e3, 1) if np.isfinite(za).any() else None,
                "lowest_min": round(float(np.nanmin(za)) * 1e3, 1) if np.isfinite(za).any() else None,
                "on_body_frac": round(float((za < rim_z - 0.008).mean()), 3),
                "rim_force_share": round(float(fr.sum() / max(Fth.sum(), 1e-9)), 3),
                "note": "contacts between the thumb's bodies and the glass, z in the glass frame; 'on body' = lowest "
                        "thumb contact more than 8 mm under the rim; rim_force_share = thumb normal force within 8 mm "
                        "of the rim / all thumb normal force, hold + carry"}
    # self-penetration / joint limits (the replay recorder: the self-collision pair set, every human hinge)
    sp = None
    if rec is not None:
        trr = rec.tr
        i_pen = int(np.argmax(trr["pen_checked"])) if trr["pen_checked"] else 0
        i_lim = int(np.argmax(trr["limit_excess"])) if trr["limit_excess"] else 0
        sp = {"self_pen_checked_mm": round(float(max(trr["pen_checked"] or [0])), 3),
              "self_pen_checked_where": rec.pair_names[trr["pen_checked_pair"][i_pen]] if trr["pen_checked"] and trr["pen_checked_pair"][i_pen] >= 0 else None,
              "self_pen_excluded_growth_mm": round(float(max(trr["pen_excl_growth"] or [0])), 3),
              "self_pen_excluded_growth_where": (lambda i: rec.pair_names[trr["pen_excl_growth_pair"][i]]
                                                 if trr["pen_excl_growth_pair"][i] >= 0 else None)(
                  int(np.argmax(trr["pen_excl_growth"]))) if trr["pen_excl_growth"] else None,
              "joint_limit_excess_deg": round(float(max(trr["limit_excess"] or [0])), 3),
              "joint_limit_excess_where": rec.lim_names[trr["limit_joint"][i_lim]] if trr["limit_excess"] and trr["limit_joint"][i_lim] >= 0 else None,
              "coupled_limit_excess": round(float(max(trr["coupled_excess"] or [0])), 5),
              "source": rec.metrics.pairs.source, "pairs": int(len(rec.metrics.pairs.g1))}
    elif tr_met.get("pen"):
        a_ = np.asarray(tr_met["pen"])
        sp = {"self_pen_checked_mm": round(float(a_[:, 0].max()), 3), "self_pen_excluded_growth_mm": round(float(a_[:, 1].max()), 3),
              "joint_limit_excess_deg": round(float(a_[:, 2].max()), 3)}
    # success
    lift_h = float(cup_p[:, 2].max() - z0)
    end_tilt = float(tilt[-1])
    end_on_table = abs(float(cup_p[-1, 2]) - z0) < 0.004
    end_free = float(segF[-1].sum()) < 0.05
    released = "release" in ev
    full = (not short)
    if full:      # lifted >= 10 cm, then set down upright on the table and let go
        success = bool(err is None and lift_h >= 0.10 and end_tilt < 5.0 and end_on_table and released and end_free)
    else:         # short test: lifted >= 25 mm and still held up (>= 20 mm), upright, at the end of the hold
        success = bool(err is None and lift_h >= 0.025 and float(cup_p[-1, 2]) - z0 >= 0.02 and end_tilt < 8.0)
    w_tilt = win("carry", "return")
    spill = {"n_particles": n_p, "outside_start": int(outside[0]) if len(outside) else 0,
             "spilled_end": int(outside[-1]) if len(outside) else 0,
             "peak_outside_carry_tilt": int(outside[w_tilt].max()) if w_tilt.any() and n_p else 0,
             "peak_outside_any": int(outside.max()) if n_p else 0}
    # hand speed: stops (< 1 cm/s for > 0.15 s) between the reach onset and the release, outside the requested hold
    sp_h = np.r_[0.0, np.linalg.norm(np.diff(hand_p, axis=0), axis=1) / np.maximum(np.diff(T), 1e-9)]
    sp_s = np.convolve(sp_h, np.ones(5) / 5, mode="same")
    w_move = win("reach", "release") & ~win("hold", "carry")
    slow = (sp_s < 0.01) & w_move
    stops, run_, stop_list = 0, 0, []
    for i_, v_ in enumerate(slow):
        run_ = run_ + 1 if v_ else 0
        if run_ == 9:              # 0.15 s at 60 Hz
            stops += 1
            stop_list.append([round(float(T[i_ - 8]), 2), stages[int(rows["stage_i"][i_])]])
        elif run_ > 9:
            stop_list[-1].append(round(float(T[i_]), 2)) if len(stop_list[-1]) == 2 else stop_list[-1].__setitem__(2, round(float(T[i_]), 2))
    step = 6                       # 10 Hz traces for the report page
    ii = np.arange(0, len(T), step)
    p_rel0 = None
    slip_tr = []
    for i in ii:
        pr = hand_R[i].T @ (cup_p[i] - hand_p[i])
        if w_held[i] and p_rel0 is None:
            p_rel0 = pr
        slip_tr.append(round(float(np.linalg.norm(pr - p_rel0)) * 1e3, 2) if (p_rel0 is not None and w_held[i]) else None)
    traces = {"t": [round(float(x), 2) for x in T[ii]], "hand_speed_mps": [round(float(x), 3) for x in sp_s[ii]],
              "cup_z_mm": [round(float(x - z0) * 1e3, 1) for x in cup_p[ii, 2]], "cup_tilt_deg": [round(float(x), 2) for x in tilt[ii]],
              "grip_N": [round(float(x), 2) for x in segF[ii].sum(axis=1)],
              **{f"F_{s_}_N": [round(float(x), 2) for x in segF[ii, j]] for j, s_ in enumerate(seg_names)},
              "outside": [int(x) for x in outside[ii]], "slip_in_palm_mm": slip_tr,
              "stage": [stages[int(rows["stage_i"][i])] for i in ii]}
    fp_end = model_fingerprint(m, g_bodies, g_geoms)
    pad_g = np.nonzero(g_pad)[0]
    audit_runtime = {"ticks_checked": guard["steps"], "ticks_with_force_on_glass_or_water": guard["force_steps"],
                     "first_force_t": guard["first_force_t"], "model_fingerprint_audit": fp_audit,
                     "model_fingerprint_end": fp_end, "model_unchanged": fp_audit == fp_end,
                     "guarded": {"bodies": int(len(g_bodies)), "dofs": int(len(g_dofs)), "geoms": int(len(g_geoms))},
                     "pad_mu_end_max": round(float(m.geom_friction[pad_g, 0].max()), 3) if len(pad_g) else None,
                     "ok": guard["force_steps"] == 0 and fp_audit == fp_end,
                     "note": "xfrc_applied / qfrc_applied on the glass's bodies and its water's checked after every "
                             "policy tick (env.step); parameters that could hold the glass hashed at the audit and at "
                             "the end (gravity, step and solver options incl. noslip, the guarded bodies' mass, "
                             "inertia, gravcomp, the guarded geoms' contact parameters and size, equalities, explicit "
                             "pairs on the guarded geoms); the fingertip pads' friction follows its load law by design"}
    if not audit_runtime["ok"]:
        success = False
        err = err or "runtime no-glue guard failed: " + json.dumps({k: audit_runtime[k] for k in (
            "ticks_with_force_on_glass_or_water", "model_unchanged")})
    metrics = {
        "variant": variant, "tag": run_tag(pol.cfg), "provenance": provenance(),
        "body": resolved_body(variant, body_extra), "body_extra": dict(body_extra or {}),
        "noslip_iterations": int(noslip), "seed": int(seed),
        "subject": {kk: sc.constants["subject"].get(kk) for kk in ("set", "version", "id", "mass_kg", "stature_m")},
        "seat_height_m": SUBJECTS[subject_key(subject)]["seat_height"],
        "grip_regulation": ({"cfg": pol.cfg["grip_reg"], "alpha_end": round(pol.reg["alpha"], 3),
                             "slip_since_start_max_mm": round(pol.reg.get("slip_max", 0.0), 2),
                             "alpha_min_seen": round(min(x.get("alpha", 1.0) for x in pol.trace), 3),
                             "goal_ratio_end": round(pol.reg["ratio"], 3), "slip_events": pol.reg["slip_events"],
                             "press_relaxed_mm": round(pol.reg["press"] * 1e3, 2),
                             "effort_scale_end": round(pol.reg.get("beta", 1.0), 4),
                             "effort_end": [round(float(x), 4) for x in pol.grip[:5]]} if pol.reg else None),
        "motion": {"stops_outside_hold": int(stops), "stops": stop_list,
                   "note": "a stop = wrist slower than 1 cm/s for > 0.15 s between the reach onset and the release, "
                           "outside the requested 3 s hold; the closure on the glass, the dwell at the drinking tilt "
                           "and the set-down are planned stops", "peak_hand_speed_mps": round(float(sp_s[w_move].max()), 3) if w_move.any() else None},
        "traces_10hz": traces,
        "short": short, "perturbation": {"cup_xy": [round(x, 4) for x in pert["cup_xy"]], "dxy_mm": pert["dxy_mm"],
                                         "timing_jitter": pert["jitter"]},
        "success": success, "error": err,
        "criteria": {"lift_mm": round(lift_h * 1e3, 1), "end_tilt_deg": round(end_tilt, 2), "end_on_table": end_on_table,
                     "released": released, "hand_off_cup_at_end": end_free},
        "events": pol.events,
        "cup_tilt_deg": {"max_hold": round(float(tilt[w_hold].max()), 2) if w_hold.any() else None,
                         "max_carry_tilt": round(float(tilt[w_tilt].max()), 2) if w_tilt.any() else None,
                         "target": pol.cfg["tilt_deg"]},
        "slip": {"hold": slip_stats(w_hold), "hold_and_carry": slip_stats(w_hc), "whole_hold_lift_to_release": slip_stats(w_held)},
        "water": spill, "grip": grip, "contacts_per_segment": contacts,
        "penetration": {"hand_cup_rigid_max_mm": round(float(np.max(rows["pen_rigid"])) * 1e3, 3),
                        "hand_cup_pad_max_mm": round(float(np.max(rows["pen_pad"])) * 1e3, 3),
                        "hand_cup_rigid_max_mm_held": round(float(np.max(np.asarray(rows["pen_rigid"])[w_held])) * 1e3, 3) if w_held.any() else None},
        "self_and_limits": sp, "thumb": thumb,
        "timing": {"sim_s": round(sim_t, 3), "wall_s": round(wall, 2), "physics_wall_s": round(sim_wall, 2),
                   "rtf_total": round(sim_t / wall, 3) if wall else None,
                   "rtf_physics": round(sim_t / sim_wall, 3) if sim_wall else None},
        "audit": {k: aud[k] for k in ("ok", "violations", "counts", "hand_cup_contact", "guarded", "invisible_colliders",
                                      "equalities", "mocap", "hooks", "assist")},
        "audit_runtime": audit_runtime,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in pol.cfg.items()},
        "notes": ["the scene is compiled with noslip 10 and m.opt.noslip_iterations is set to the run's value before "
                  "reset (scene.py refuses body contact v3 without noslip; this keeps the settled initial state identical)"],
        "scene": {"cup": {k: cup_c[k] for k in ("outer_radius", "rim_z", "inner_height", "mass", "fill_fraction")
                          if k in cup_c}, "cup_params": {**CUP_PARAMS, **(cup_params or {})}, "fill_height_fraction": FILL,
                  "particles": n_p, "particle_mass_kg": m_p, "water_kg": round(n_p * m_p, 4)},
        "files": {},
    }
    # ---- files -------------------------------------------------------------------------------------------------
    if traj and tr_t:
        meta_json = {"title": f"Cup of water: body {variant}, noslip {noslip}, seed {seed}", "group": "Cup of water",
                     "frame_body": "cup", "contact_object": ["cup"]}
        np.savez_compressed(out / "traj.npz", time=np.asarray(tr_t), qpos=np.stack(tr_q), qvel=np.stack(tr_v),
                            ctrl=np.stack(tr_c), stiffness=np.stack(tr_s), grip=np.stack(tr_g),
                            **{f"metric_{k_}": np.asarray(v, np.float32) for k_, v in tr_met.items() if k_ != "pen"},
                            meta_json=np.array(json.dumps(meta_json)), scene_xml=np.array(Path(env.scene_xml_path).read_text()))
        metrics["files"]["traj"] = str(out / "traj.npz")
    if rec is not None:
        try:
            from hoigenbench.viz.replay import save_run
            phases = [{"t": round(t_, 3), "label": n_} for t_, n_ in pol.events]
            table = [{"label": "success", "value": str(success), "unit": ""},
                     {"label": "slip in the palm, hold + carry", "value":
                      f"{(metrics['slip']['hold_and_carry'] or {}).get('max_mm')} mm / "
                      f"{(metrics['slip']['hold_and_carry'] or {}).get('max_deg')} deg", "unit": ""},
                     {"label": "water spilled (end / peak in the tilt)", "value":
                      f"{spill['spilled_end']} / {spill['peak_outside_carry_tilt']} of {n_p}", "unit": "particles"},
                     {"label": "grip / slip limit (hold)", "value": str((grip or {}).get("grip_over_slip_limit")), "unit": "x"}]
            body = {**resolved_body(variant, body_extra), "noslip": int(noslip), "label": variant + body_suffix(body_extra)}
            subj_lab = {"c000": "SOMA-X c000", "smplx": "SMPL-X neutral"}[subject_key(subject)]
            b = rec.finish(name=f"cup_of_water_s{seed}",
                           title=f"Cup of water ({subj_lab}, body {variant}, noslip {noslip}, seed {seed})",
                           fps=30.0, duration=sim_t, group="Cup of water",
                           demonstrates="Grasp, lift, hold, carry + tilt and set down a glass of particle water by contact "
                                        "friction alone (no assist, welds or hidden colliders).",
                           accurate="The glass stays put in the palm (slip of a few mm / deg at most) and no water leaves it.",
                           thresholds={"spilled": (0, 5, "final"), "cup_tilt_deg": (35, 45)},
                           labels={"spilled": ["Particles outside the glass", ""], "grip_N": ["Grip: hand normal force on the glass", "N"],
                                   "cup_tilt_deg": ["Glass tilt", "deg"]},
                           table=table, phases=phases, camera={"focus": "cup", "distance": 0.55, "azimuth": -140, "elevation": -20},
                           body=body, subject={kk: sc.constants["subject"].get(kk) for kk in ("set", "version", "id", "mass_kg", "stature_m")},
                           error=err, log=None)
            tg = metrics.get("tag") or ""
            bdir = save_run(b, out.parent.parent / "viewer" / f"{DIR_NAME.get(variant, variant)}{body_suffix(body_extra)}"
                                                                f"_ns{noslip}{'_' + tg if tg else ''}")
            from hoigenbench.viz.replay import check_no_mesh
            bad = check_no_mesh(bdir)
            if bad:
                metrics["files"]["bundle_mesh_violation"] = bad
            metrics["files"]["bundle"] = str(bdir)
        except Exception as e:
            metrics["files"]["bundle_error"] = f"{type(e).__name__}: {e}"
    if writer is not None:
        from hoigenbench.report.render import save_png, keyframe_strip
        sel = kf_imgs[:6]
        for i, (nm, t_, img) in enumerate(sel):
            save_png(img, out / f"keyframe_{i}_{nm}.png")
        if sel:
            save_png(keyframe_strip([im for _, _, im in sel], None, ncols=2), out / "keyframes.png")
        metrics["files"]["video"] = str(out / "video.mp4")
        metrics["files"]["keyframes"] = [str(out / f"keyframe_{i}_{nm}.png") for i, (nm, _, _) in enumerate(sel)]
        ren.close()
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    if log:
        log(f"[cup] {variant} ns{noslip} s{seed}: success {success} lift {lift_h*1e3:.0f} mm slip "
            f"{(metrics['slip']['hold_and_carry'] or {}).get('max_mm')} mm spill {spill['spilled_end']}/{spill['peak_outside_carry_tilt']} "
            f"grip/slip {(grip or {}).get('grip_over_slip_limit')} RTF {metrics['timing']['rtf_total']} err {err}")
    return metrics


# =====================================================================================================================
# re-rendering a saved run (render only: traj.npz's qpos through the kinematics; nothing is simulated)
# =====================================================================================================================
KF_OFFSETS = {"close": 0.0, "lift": 0.05, "hold": 1.5, "return": -0.3, "release": 0.0}    # run_one's keyframe plan
HOLD_VIEWS = {"front": dict(azimuth=-150.0, elevation=-15.0), "thumb": dict(azimuth=-60.0, elevation=-20.0),
              "top": dict(azimuth=-150.0, elevation=-75.0)}     # the grasp agent's hold stills: 0.45 m from glass + 5 cm
RENDER_MODES = ("colliders", "skin")


def keyframe_indices(times: np.ndarray, events) -> list[tuple[str, int, str]]:
    """[(name, frame index, stage label)] of run_one's keyframes in a saved trajectory: each phase event's frame at its
    offset (KF_OFFSETS; no earlier than the event itself, as run_one only plans it once the event has fired), then the
    last frame ("end")."""
    times = np.asarray(times, float)
    ev = sorted((float(t), str(n)) for t, n in events)
    out = []
    for t_ev, name in ev:
        off = KF_OFFSETS.get(name)
        if off is None:
            continue
        t_k = max(t_ev + off, t_ev + 1e-9)
        i = int(min(np.searchsorted(times, t_k), len(times) - 1))
        stage = next((n for t, n in reversed(ev) if t <= times[i]), "")
        out.append((name if name != "return" else "tilted", i, stage))
    out = out[:5]
    out.append(("end", len(times) - 1, "end"))
    return out


def rerender(run: str | Path, render: str = "skin", views: bool = True, log=print) -> dict:
    """Re-render a saved run's keyframes (and a three-view hold still) from its traj.npz, without simulating: the
    stored qpos of each keyframe through mj_kinematics, in a render-only copy of the stored scene. render "skin" draws
    the person as the SMPL-X skin posed on the links (hoigenbench.report.skin; SMPL-X subjects only, local PNGs only),
    "colliders" as the collision geometry (as run_one's keyframes). Writes keyframe_<i>_<name>_<render>.png,
    keyframes_<render>.png and hold_views_<render>.png next to the run; returns their paths."""
    import mujoco
    from hoigenbench.report.render import Renderer, annotate, save_png, keyframe_strip
    from hoigenbench.report.skin import SkinView, forbidden_out
    run = Path(run)
    if render not in RENDER_MODES:
        raise ValueError(f"render must be one of {RENDER_MODES}")
    if forbidden_out(run):
        raise ValueError(f"{run}: renders are local stills next to a run, never in a site or viewer-bundle tree")
    z = np.load(run / "traj.npz")
    met = json.loads((run / "metrics.json").read_text())
    xml = str(z["scene_xml"]) if "scene_xml" in z.files else (run / "scene.xml").read_text()
    times, qpos = z["time"], z["qpos"]
    variant, noslip, seed = met.get("variant"), met.get("noslip_iterations"), met.get("seed")
    if render == "skin":
        subj = (met.get("config") or {}).get("_subject") or met.get("subject") or {}
        if not (isinstance(subj, dict) and subj.get("set") == "smplx"):
            raise ValueError(f"--render skin needs an SMPL-X subject (this run: {subj})")
        sv = SkinView(xml, sid=subj.get("id", "neutral"))
        m, d, ren = sv.model, sv.data, sv.ren

        def pose(q):
            sv.set_qpos(q)
    else:
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        ren = Renderer(m, 640, 480)

        def pose(q):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
    side = ren.free_camera(**SIDE_CAM)
    sfx = f"_{render}"
    files = {"keyframes": []}
    imgs = []
    for k, (nm, i, stage) in enumerate(keyframe_indices(times, met.get("events") or [])):
        pose(qpos[i])
        a = annotate(ren.render(d, "hand_right"), f"t {times[i]:5.2f} s  {stage}")
        b = annotate(ren.render(d, side), f"{variant} noslip {noslip} seed {seed}", corner="tr")
        img = np.concatenate([a, b], axis=1)
        imgs.append(img)
        files["keyframes"].append(str(save_png(img, run / f"keyframe_{k}_{nm}{sfx}.png")))
        if views and nm == "hold":
            pc = d.xpos[m.body("cup").id] + np.array([0.0, 0.0, 0.05])
            hv = [annotate(ren.render(d, ren.free_camera(distance=0.45, lookat=pc, **cam)),
                           f"t {times[i]:5.2f} s  hold  {vn}") for vn, cam in HOLD_VIEWS.items()]
            files["hold_views"] = str(save_png(np.concatenate(hv, axis=1), run / f"hold_views{sfx}.png"))
    if imgs:
        files["strip"] = str(save_png(keyframe_strip(imgs, None, ncols=2), run / f"keyframes{sfx}.png"))
    ren.close()
    if log:
        log(f"[cup] re-rendered {run} ({render}): {files.get('strip')}")
    return files


# =====================================================================================================================
# summary across runs
# =====================================================================================================================
def _margins_str(mg) -> str:
    if not mg:
        return "-"
    return " / ".join(str(mg.get(k)) for k in ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex"))


def _thumb_z_str(tz) -> str:
    if not tz:
        return "- | - | -"
    return (f"{tz.get('distal_mean')} / {tz.get('lowest_mean')} @ {tz.get('distal_az_from_palm_deg')} | "
            f"{tz.get('on_body_frac')} | {tz.get('rim_force_share')}")


def _peak_str(pk) -> str:
    if not pk:
        return "-"
    fingers = max(pk.get(f, 0.0) for f in ("index", "middle", "ring", "little"))
    return f"{pk.get('total')} ; {pk.get('palm')} / {pk.get('thumb')} / {round(fingers, 2)}"


def _cmap_str(cm, n: int = 6) -> str:
    if not cm:
        return "-"
    short = {"RightHand": "palm", "RightHandThumb1": "th1", "RightHandThumb2": "th2", "RightHandThumb3": "th3"}
    def nm(k):
        if k in short:
            return short[k]
        k = k.replace("RightHand", "")
        return k[:2].lower() + k[-1]                       # In2 = index proximal phalanx, Pi4 = little distal
    return " ".join(f"{nm(k)}:{v['share']:.2f}" for k, v in list(cm.items())[:n])


def summarize(root: Path | None = None) -> dict:
    """Collect every <root>/<variant>_ns<k>/<seed>/metrics.json into summary.json and a markdown table (root: the c000
    results by default; results_root("smplx") for SMPL-X)."""
    root = RESULTS if root is None else root
    rows = []
    for p in sorted(Path(root).glob("*_ns*/*/metrics.json")):
        try:
            mt = json.loads(p.read_text())
        except ValueError:
            continue
        if mt.get("short"):
            continue
        g = mt.get("grip") or {}
        sl = (mt.get("slip") or {}).get("hold_and_carry") or {}
        cs = mt.get("contacts_per_segment") or {}
        sp = mt.get("self_and_limits") or {}
        th = mt.get("thumb") or {}
        pe = mt.get("penetration") or {}
        w = mt.get("water") or {}
        ph = g.get("grip_over_slip_limit_by_phase") or {}
        rows.append({"variant": mt["variant"] + body_suffix(mt.get("body_extra")) + (f"+{mt['tag']}" if mt.get("tag") else ""),
                     "noslip": mt["noslip_iterations"], "seed": mt["seed"],
                     "ratio_carry": (ph.get("carry_tilt") or {}).get("mean"), "palm_carry": g.get("palm_N_carry_mean"),
                     "success": mt["success"], "lift_mm": mt["criteria"]["lift_mm"], "slip_mm": sl.get("max_mm"),
                     "slip_deg": sl.get("max_deg"), "spilled_end": w.get("spilled_end"),
                     "spill_peak_tilt": w.get("peak_outside_carry_tilt"), "tilt_max": (mt.get("cup_tilt_deg") or {}).get("max_carry_tilt"),
                     "grip_N": g.get("total_N_mean"), "grip_over_load": g.get("grip_over_load"),
                     "grip_over_slip": g.get("grip_over_slip_limit"), "contacts": cs.get("total_mean"),
                     "contacts_seg": {k: v["mean"] for k, v in cs.items() if isinstance(v, dict)},
                     "pen_hand_cup_mm": pe.get("hand_cup_rigid_max_mm"), "pen_pad_mm": pe.get("hand_cup_pad_max_mm"),
                     "self_pen_mm": sp.get("self_pen_checked_mm"), "limit_excess_deg": sp.get("joint_limit_excess_deg"),
                     "limit_where": sp.get("joint_limit_excess_where"),
                     "thumb_near_limit": th.get("frac_any_joint_near_limit"), "thumb_two_near": th.get("frac_two_joints_near_limit"),
                     "thumb_margin_min": th.get("margin_deg_min_any_hold"), "thumb_margins": th.get("margin_deg_min_hold"),
                     "thumb_z": th.get("contact_z_mm_hold"), "closure_peak": g.get("closure_peak_N"),
                     "grip_over_slip_mu": g.get("grip_over_slip_limit_mu"), "grip_over_slip_mu_carry": g.get("grip_over_slip_limit_mu_carry"),
                     "mu_eff": g.get("mu_eff_hold"), "contact_map": g.get("contact_map_hold"),
                     "rtf": (mt.get("timing") or {}).get("rtf_total"), "rtf_physics": (mt.get("timing") or {}).get("rtf_physics"),
                     "audit_ok": (mt.get("audit") or {}).get("ok"),
                     "audit_runtime_ok": (mt.get("audit_runtime") or {}).get("ok"),
                     "sim_source": (mt.get("provenance") or {}).get("sim_source"),
                     "generated": (mt.get("provenance") or {}).get("generated"),
                     "wrist_clear": ((mt.get("provenance") or {}).get("flags") or {}).get("FOREARM_WRIST_CLEAR"),
                     "error": mt.get("error"), "path": str(p.parent)})
    hdr = ("| body | noslip | seed | success | lift mm | slip mm / deg | spilled end / peak | tilt max | grip N | grip/load | "
           "grip/slip limit (hold / carry) | palm N (carry) | contacts | hand-cup pen mm (rigid / pad) | self-pen mm | "
           "limit excess deg | thumb near limit | RTF | grip/slip mu (hold / carry) | thumb margin min deg (cmc f/a/o, mcp, ip) | "
           "thumb contact z mm (distal / lowest; rim 100) @ az from palm | thumb on body frac | thumb rim-force share | "
           "closure peak N (total; palm / thumb / fingers max) | contact map (share) |")
    lines = [hdr, "|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['noslip']} | {r['seed']} | {'yes' if r['success'] else 'NO'} | {r['lift_mm']} | "
                     f"{r['slip_mm']} / {r['slip_deg']} | {r['spilled_end']} / {r['spill_peak_tilt']} | {r['tilt_max']} | "
                     f"{r['grip_N']} | {r['grip_over_load']} | {r['grip_over_slip']} / {r['ratio_carry']} | {r['palm_carry']} | "
                     f"{r['contacts']} | "
                     f"{r['pen_hand_cup_mm']} / {r['pen_pad_mm']} | {r['self_pen_mm']} | {r['limit_excess_deg']} | "
                     f"{r['thumb_near_limit']} | {r['rtf']} | {r['grip_over_slip_mu']} / {r['grip_over_slip_mu_carry']} | "
                     f"{_margins_str(r['thumb_margins'])} | {_thumb_z_str(r['thumb_z'])} | {_peak_str(r['closure_peak'])} | "
                     f"{_cmap_str(r['contact_map'])} |")
    md = "\n".join(lines)
    out = {"runs": rows, "markdown": md}
    Path(root).mkdir(parents=True, exist_ok=True)
    (Path(root) / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    (Path(root) / "summary.md").write_text("# Cup of water: summary\n\n" + md + "\n")
    return out


# =====================================================================================================================
# CLI
# =====================================================================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hoigenbench.validation.cup_of_water", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one run")
    r.add_argument("--variant", default="v2", choices=sorted(VARIANTS))
    r.add_argument("--preset", default=None, help="body preset (hoigenbench.sim.body.BODY_PRESETS), overrides --variant")
    r.add_argument("--noslip", type=int, default=10)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--video", action="store_true")
    r.add_argument("--no-record", action="store_true", help="no replay bundle")
    r.add_argument("--short", action="store_true", help="reach + close + lift 3 cm + hold 1 s")
    r.add_argument("--grip-reg", action="store_true", help="closed-loop grip regulation (GRIP_REG_DEFAULTS); "
                   "results in <variant>_ns<k>_greg/ (mode step) or _geff/ (--grip-mode effort)")
    r.add_argument("--grip-mode", default="step", choices=("step", "strict", "effort", "track", "skill"))
    r.add_argument("--grasp", default="library", choices=("library", "wrap"), help="cup grasp: grasps.py's recipe or "
                   "grasp_wrap's natural wrap (results tagged _wrap)")
    r.add_argument("--root", default=None, help="results root (default: the subject's)")
    r.add_argument("--water", type=int, default=None, help="particle count (default: 75 %% of the glass's height)")
    r.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="controller CFG override")
    r.add_argument("--out", default=None)
    r.add_argument("--cup-params", default=None, metavar="JSON", help="validation-only overrides of CUP_PARAMS (e.g. a "
                   "taller glass: '{\"inner_height\": 0.125}'); the task's glass is unchanged")
    r.add_argument("--subject", default=DEFAULT_SUBJECT_KEY, help=f"one of {sorted(SUBJECTS)} (or set/version/id)")
    r.add_argument("--body", action="append", default=[], metavar="KEY=VALUE",
                   help="extra task.yaml body key on top of the variant's preset (repeatable; e.g. --body impedance=v4); "
                        "results go to <variant>+KEY=VALUE_ns<k>[_tag]/")
    r.add_argument("--render", default="colliders", choices=RENDER_MODES, help="keyframes: the collision geometry "
                   "(default), or also the SMPL-X skin re-rendered from traj.npz after the run (keyframes_skin.png, "
                   "local only; needs --video)")
    rr = sub.add_parser("rerender", help="re-render a saved run's keyframes from its traj.npz (no simulation)")
    rr.add_argument("runs", nargs="+", help="run folders (with traj.npz and metrics.json)")
    rr.add_argument("--render", default="colliders", choices=RENDER_MODES, help="the person as its collision geometry "
                    "(default) or as the SMPL-X skin posed on the links (SMPL-X subjects; local PNGs only)")
    rr.add_argument("--no-views", action="store_true", help="no three-view hold still")
    mx = sub.add_parser("matrix", help="variants x noslip x seeds, in parallel subprocesses")
    mx.add_argument("--subject", default=DEFAULT_SUBJECT_KEY, help=f"one of {sorted(SUBJECTS)} (or set/version/id)")
    mx.add_argument("--variants", default="v2,v3")
    mx.add_argument("--preset", default=None, help="comma list of body presets (BODY_PRESETS), replaces --variants")
    mx.add_argument("--noslip", default="10,0")
    mx.add_argument("--seeds", default="0,1,2")
    mx.add_argument("--jobs", type=int, default=2)
    mx.add_argument("--grip-reg", action="store_true")
    mx.add_argument("--grip-mode", default="step", choices=("step", "strict", "effort", "track", "skill"))
    mx.add_argument("--grasp", default="library", choices=("library", "wrap"))
    mx.add_argument("--root", default=None, help="results root (default: the subject's)")
    mx.add_argument("--no-record", action="store_true")
    mx.add_argument("--video", default="0", help="seeds that get a video (comma list, or 'all' / 'none')")
    mx.add_argument("--body", action="append", default=[], metavar="KEY=VALUE", help="as run --body")
    au = sub.add_parser("audit", help="print the no-glue audit")
    au.add_argument("--variant", default="v2", choices=sorted(VARIANTS))
    au.add_argument("--preset", default=None)
    au.add_argument("--noslip", type=int, default=10)
    au.add_argument("--subject", default=DEFAULT_SUBJECT_KEY)
    au.add_argument("--body", action="append", default=[], metavar="KEY=VALUE", help="as run --body")
    su = sub.add_parser("summary", help="summary table of every metrics.json under the subject's results folder")
    su.add_argument("--subject", default=DEFAULT_SUBJECT_KEY)
    su.add_argument("--root", default=None)
    a = ap.parse_args(argv)
    if getattr(a, "preset", None) and a.cmd in ("run", "audit"):
        a.variant = variant_for_preset(a.preset)
    if getattr(a, "preset", None) and a.cmd == "matrix":
        a.variants = ",".join(variant_for_preset(x) for x in a.preset.split(","))
    if a.cmd == "run":
        cfg = {}
        for kv in a.set:
            k, v = kv.split("=", 1)
            cfg[k] = json.loads(v)
        if a.grip_reg:
            cfg["grip_reg"] = {"mode": a.grip_mode}
        if a.grasp != "library":
            cfg["grasp"] = a.grasp
        bx = parse_body_extra(a.body)
        out = a.out or run_dir(a.variant, a.noslip, a.seed, root=a.root, tag=run_tag({**CFG, **cfg}), subject=a.subject,
                               body_extra=bx)
        run_one(a.variant, a.noslip, a.seed, out=out, video=a.video, record=not a.no_record, short=a.short,
                n_water=a.water, cfg=cfg or None, subject=a.subject,
                cup_params=json.loads(a.cup_params) if a.cup_params else None, body_extra=bx)
        if a.render == "skin" and a.video:     # render only, after the run: its outputs are already written
            rerender(out, "skin")
        return 0
    if a.cmd == "rerender":
        for rd in a.runs:
            rerender(rd, a.render, views=not a.no_views)
        return 0
    if a.cmd == "audit":
        task, ov, sc = build(a.variant, a.noslip, subject=a.subject, body_extra=parse_body_extra(a.body))
        print(json.dumps(audit(sc.model), indent=1, default=str))
        return 0
    if a.cmd == "summary":
        s = summarize(Path(a.root) if a.root else results_root(a.subject))
        print(s["markdown"])
        return 0
    if a.cmd == "matrix":
        import subprocess
        jobs = []
        vids = a.video
        for v in a.variants.split(","):
            for ns in a.noslip.split(","):
                for sd in a.seeds.split(","):
                    cmd = ["nice", "-n", "10", sys.executable, "-m", "hoigenbench.validation.cup_of_water", "run",
                           "--variant", v, "--noslip", ns, "--seed", sd, "--subject", a.subject]
                    if vids == "all" or (vids != "none" and sd in vids.split(",")):
                        cmd.append("--video")
                    if a.grip_reg:
                        cmd += ["--grip-reg", "--grip-mode", a.grip_mode]
                    if a.grasp != "library":
                        cmd += ["--grasp", a.grasp]
                    if a.root:
                        cmd += ["--root", a.root]
                    if a.no_record:
                        cmd.append("--no-record")
                    for kv in a.body:
                        cmd += ["--body", kv]
                    jobs.append(cmd)
        running: list = []
        env = {**os.environ, "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1"}
        while jobs or running:
            while jobs and len(running) < a.jobs:
                cmd = jobs.pop(0)
                d = run_dir(cmd[cmd.index("--variant") + 1], int(cmd[cmd.index("--noslip") + 1]),
                            int(cmd[cmd.index("--seed") + 1]), root=Path(a.root) if a.root else None,
                            tag=run_tag({"grasp": a.grasp, "grip_reg": {"mode": a.grip_mode} if a.grip_reg else None}),
                            subject=a.subject, body_extra=parse_body_extra(a.body))
                d.mkdir(parents=True, exist_ok=True)
                running.append((subprocess.Popen(cmd, stdout=open(d / "run.log", "w"), stderr=subprocess.STDOUT, env=env), cmd))
            time.sleep(2.0)
            for pr, cmd in list(running):
                if pr.poll() is not None:
                    running.remove((pr, cmd))
                    print(f"[matrix] done ({pr.returncode}): {' '.join(cmd[4:])}", flush=True)
        s = summarize(Path(a.root) if a.root else results_root(a.subject))
        print(s["markdown"])
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
