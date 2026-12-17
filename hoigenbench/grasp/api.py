"""hoigenbench.grasp API (v1, 2026-11-14): the contract between the object catalog, the grasp family
planners and the bench. The prose version, with examples, is hoigenbench/grasp/API.md.

Three parts:

1. CATALOG ENTRY (hoigenbench/grasp/catalog.yaml; schema owned here): a dict per object.
   `validate_entry(e)` lists what is wrong with one; `load_catalog()` / `catalog_object(name)` read the file.
2. FAMILY MODULE (hoigenbench/grasp/families/<family>.py) exposes
       FAMILY: str                      # "power" | "precision" | "flat" | "handle" | "legacy" | ...
       GRASP_TYPES: list[int]           # Feix numbers it implements (hoigenbench.grasping.TAXONOMY)
       VERSION: str                     # bump when the planner's behaviour changes (recorded with every trial)
       TUNE: dict                       # the planner's numbers (defaults); the bench records the tune it ran
       applicable(obj: dict, intent: str) -> float          # 0 cannot .. 1 the natural human choice
       grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict) -> GraspSteps
   `ctx` is the policy's SkillContext on its first tick (ctx.info = the Policy API info, ctx.obs = the first obs,
   ctx.scene / ctx.kin / ctx.hands = the skills' layers built from them). It replaces the contract's draft `info`
   argument: hand shapes need ctx.hands. A planner reads ONLY ctx.info / ctx.obs / the layers and the catalog entry
   (the policy rule: no simulator state). `tune` is {**TUNE, **overrides}.
3. BENCH PROTOCOL (bench.py / protocol.py): after the family's steps the bench appends lift 10 cm -> hold 3 s ->
   shake (15 cm sideways + a 30 deg wrist turn) -> place back -> raise the release flag -> family release -> home.

Nothing in this module touches a simulator; it is safe to give to a model under test (pure data + helpers).
"""
from __future__ import annotations

import hashlib
import importlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

API_VERSION = "1"
SCHEMA_VERSION = "1"
PKG = Path(__file__).resolve().parent
CATALOG_PATH = PKG / "catalog.yaml"
CATALOG_D = PKG / "catalog.d"     # one extension file per task author (<author>.yaml), merged by load_catalog

# ---- vocabulary ------------------------------------------------------------------------------------------------------
SIDES = ("R", "L")
PRIMITIVES = {"box": 3, "cylinder": 2, "capsule": 2, "sphere": 1, "ellipsoid": 3}   # MuJoCo size: half-sizes / radius,
                                                                                     # half-length (cylinder, capsule)
INTENTS = ("lift-hold-place", "pour", "carry", "tool_use", "rotate_in_hand", "press_while_held", "insert", "actuate",
           "stabilise")
INTENT_ALIASES = {"tool use": "tool_use", "tool-use": "tool_use", "rotate in hand": "rotate_in_hand",
                  "rotate-in-hand": "rotate_in_hand", "press while held": "press_while_held",
                  "press-while-held": "press_while_held", "lift_hold_place": "lift-hold-place", "lift": "lift-hold-place"}
SUPPORT_POSES = ("upright", "flat", "on_side", "hanging", "mounted")
SUPPORTS = ("table", "shelf", "rack", "holder", "counter", "wall", "floor", "fixture")
KINDS = ("free", "fixture_part", "deformable", "furniture")
FAMILIES = ("power", "precision", "flat", "handle")
FAMILY_ALIASES = {"W": "power", "N": "precision", "F": "flat", "K": "handle", "none": None, "None": None, None: None}

# ---- bench protocol numbers (the bench contract; chosen, not validated) ---------------------------------------------
LIFT_DZ = 0.10            # m above the start
HOLD_S = 3.0              # s held still at the lift pose
SHAKE_DX = 0.15           # m sideways (toward the body midline)
SHAKE_TURN_DEG = 30.0     # wrist turn at the shaken pose
PERTURB_DXY = 0.03        # m, uniform +- in x and y (unless the entry's support.range says otherwise)
PERTURB_YAW_DEG = 30.0    # deg, uniform +- about the nominal yaw
# fixtures (the handle protocol): where to open to, per fixture type: ("delta", from q_closed) or ("range_hi", its stop)
FIXTURE_OPEN = {"drawer": ("delta", 0.10), "cabinet_door": ("delta", math.radians(30.0)), "lever": ("range_hi", None),
                "knob": ("delta", math.radians(90.0))}
FIXTURE_HOLD_S = 1.0      # s held open
FIXTURE_DXY = 0.02        # m, the mount's spot perturbation (x / y)
FIXTURE_DZ = 0.02         # m, the handle height perturbation (the fixture builders: params.handle_dz)
# thin-rod rule (2026-11-14): MuJoCo's convex cylinder-box contact at the default ccd_tolerance
# (1e-6) spins a lying thin cylinder (a pen) by itself; the bench runs every object with a cylinder part of radius
# <= THIN_ROD_R with the accurate CCD below (recorded as trial.json physics_overrides); everything else at the defaults
THIN_ROD_R = 0.010        # m
THIN_ROD_PHYSICS = {"ccd_tolerance": 1e-10, "ccd_iterations": 200}
TUNED_SEEDS = tuple(range(1, 9))          # 1-8: tuning
HELD_OUT_SEEDS = tuple(range(101, 121))   # 101-120: held out (never tuned on)
FRESH_SEEDS = tuple(range(121, 141))      # 121-140: a fresh held-out block (confirmation of cells that pass on 101-120):
                                          # split "fresh", reported apart, never tuned on
BENCH_RNG_BASE = 20_000                   # placement draws: default_rng(BENCH_RNG_BASE + seed): dx, dy, dyaw
# the object's nominal spot on drink_water's table, in front of each hand (drink_water's cup spot for the right hand,
# whose right-hand reach this body is known to make; its mirror for the left)
SPOT = {"R": (0.13, 0.22), "L": (-0.13, 0.22)}
STEP_PREFIX_BENCH = "bench_"              # step names the bench reserves; families must not use the prefix


# ---- catalog ---------------------------------------------------------------------------------------------------------
def norm_intent(intent: str | None) -> str:
    s = str(intent or "lift-hold-place").strip()
    return INTENT_ALIASES.get(s, s)


def norm_family(fam) -> str | None:
    return FAMILY_ALIASES.get(fam, fam)


def entry_family(obj: dict) -> str | None:
    return norm_family(obj.get("family", obj.get("primary_family")))


def part_type(p: dict) -> str:
    return str(p.get("primitive", p.get("type", "")))


def validate_entry(e: dict) -> list[str]:
    """Problems with one catalog entry (empty list = fine). Deformables and furniture need no parts."""
    errs = []
    e = _fix_yaml_keys(e)
    nm = e.get("name")
    if not nm or not isinstance(nm, str):
        errs.append("name missing")
    kind = e.get("kind", "free")
    if kind not in KINDS:
        errs.append(f"{nm}: kind {kind!r} not in {KINDS}")
    benchable = kind in ("free", "fixture_part") and e.get("parts")
    if kind in ("free", "fixture_part") and not e.get("parts"):
        errs.append(f"{nm}: a {kind} object needs parts")
    for i, p in enumerate(e.get("parts") or []):
        t = part_type(p)
        if t not in PRIMITIVES:
            errs.append(f"{nm}: part {i} primitive {t!r} not in {sorted(PRIMITIVES)}")
            continue
        sz = p.get("size")
        if not isinstance(sz, (list, tuple)) or len(sz) < PRIMITIVES[t] or any(float(v) <= 0 for v in sz[:PRIMITIVES[t]]):
            errs.append(f"{nm}: part {p.get('name', i)} size {sz!r}: {PRIMITIVES[t]} positive numbers for a {t}")
        for k, n in (("pos", 3), ("quat", 4)):
            if k in p and (not isinstance(p[k], (list, tuple)) or len(p[k]) != n):
                errs.append(f"{nm}: part {p.get('name', i)} {k} needs {n} numbers")
    if benchable:
        m = e.get("mass")
        if not isinstance(m, (int, float)) or m <= 0:
            errs.append(f"{nm}: mass (kg) must be > 0")
        sup = e.get("support") or {}
        if sup.get("pose", "upright") not in SUPPORT_POSES:
            errs.append(f"{nm}: support.pose {sup.get('pose')!r} not in {SUPPORT_POSES}")
        if sup.get("on", "table") not in SUPPORTS:
            errs.append(f"{nm}: support.on {sup.get('on')!r} not in {SUPPORTS}")
    for it in e.get("intents") or []:
        if norm_intent(it) not in INTENTS:
            errs.append(f"{nm}: intent {it!r} not in {INTENTS}")
    fam = entry_family(e)
    if fam is not None and fam not in FAMILIES:
        errs.append(f"{nm}: family {e.get('family')!r} not in {FAMILIES} (or W/N/F/K/none)")
    for g in e.get("grasps") or []:
        if not isinstance(g, dict) or not isinstance(g.get("feix"), int):
            errs.append(f"{nm}: grasps entries need an integer `feix`")
    return errs


def _fix_yaml_keys(d):
    """PyYAML (YAML 1.1) reads the bare keys `on` / `off` / `yes` / `no` as booleans: `support: {on: table}` arrives as
    {True: 'table'}. Turn bool keys back into the words (on / off) recursively."""
    if isinstance(d, dict):
        return {("on" if k is True else "off" if k is False else k): _fix_yaml_keys(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_fix_yaml_keys(v) for v in d]
    return d


def normalize_entry(e: dict) -> dict:
    """A catalog entry with YAML's bool keys fixed (support.on) and the family alias resolved into `family`."""
    e = _fix_yaml_keys(dict(e))
    if "family" in e or "primary_family" in e:
        e["family"] = entry_family(e) or "none"
    return e


def _read_yaml_catalog(p: Path) -> dict:
    import yaml
    d = yaml.safe_load(p.read_text()) or {}
    if isinstance(d, list):
        d = {"objects": d}
    d.setdefault("objects", [])
    d["objects"] = [normalize_entry(o) for o in d["objects"] or [] if isinstance(o, dict)]
    return d


class CatalogError(ValueError):
    """A catalog.d file redefines an existing object name (or cannot be read): raised by load_catalog(strict=True)."""


def load_catalog(path: str | Path | None = None, catalog_d: str | Path | None = None, strict: bool = False) -> dict:
    """The catalog as a dict ({version, materials, refs, classes, objects: [...]}). With the default catalog (path
    None) the extension files catalog.d/*.yaml (one per task author; same schema: `objects`, optional
    `materials` / `refs` / `classes`) are merged in file-name order: their objects are appended with `_source:
    catalog.d/<file>`; a duplicate name is REJECTED (the first definition stays; the error is listed in
    `catalog_d_conflicts`, and strict=True raises CatalogError: `hgb grasptest check` fails on it); materials / refs /
    classes keys are added when new (conflicts listed the same way). The entries are validated by validate_entry
    (hgb grasptest check; is_benchable needs a valid entry)."""
    p = Path(path) if path else CATALOG_PATH
    d = _read_yaml_catalog(p) if p.exists() else {"version": None, "objects": []}
    ddir = Path(catalog_d) if catalog_d is not None else (CATALOG_D if path is None else None)
    if ddir is not None and ddir.is_dir():
        names = {o.get("name") for o in d["objects"]}
        conflicts = []
        for f in sorted(ddir.glob("*.yaml")):
            try:
                ext = _read_yaml_catalog(f)
            except Exception as e:                                      # noqa: BLE001  (an author's file mid-edit)
                conflicts.append({"file": f.name, "error": f"{type(e).__name__}: {e}"})
                continue
            for o in ext["objects"]:
                if o.get("name") in names:
                    first = next((x.get("_source", "catalog.yaml") for x in d["objects"] if x.get("name") == o.get("name")),
                                 "catalog.yaml")
                    conflicts.append({"file": f.name, "object": o.get("name"), "error":
                                      f"duplicate object name {o.get('name')!r} in catalog.d/{f.name}: already defined in "
                                      f"{first}; REJECTED (rename it, or ask the owner of {first} for a change)"})
                    continue
                o["_source"] = f"catalog.d/{f.name}"
                names.add(o.get("name"))
                d["objects"].append(o)
            for key in ("materials", "refs"):
                for k, v in (ext.get(key) or {}).items():
                    tgt = d.setdefault(key, {}) or {}
                    if k in tgt and tgt[k] != v:
                        conflicts.append({"file": f.name, key: k, "kept": "first definition"})
                    else:
                        tgt[k] = v
                    d[key] = tgt
            if ext.get("classes"):
                have = {c.get("id") for c in d.get("classes") or [] if isinstance(c, dict)}
                for c in ext["classes"]:
                    if isinstance(c, dict) and c.get("id") not in have:
                        d.setdefault("classes", []).append(c)
        if conflicts:
            d["catalog_d_conflicts"] = conflicts
            if strict:
                raise CatalogError("; ".join(c.get("error") or str(c) for c in conflicts))
    return d


def catalog_objects(path: str | Path | None = None, benchable_only: bool = False) -> list[dict]:
    objs = list(load_catalog(path).get("objects") or [])
    if benchable_only:
        objs = [o for o in objs if is_benchable(o)]
    return objs


def catalog_object(name: str, path: str | Path | None = None) -> dict:
    for o in catalog_objects(path):
        if o.get("name") == name:
            return o
    raise KeyError(f"no catalog object {name!r} in {path or CATALOG_PATH}")


def is_benchable(o: dict) -> bool:
    """A rigid free object with parts and a mass (lift / hold / shake / place protocol), or a fixture part whose
    entry names a registered fixture builder (`builder.type`: the actuate protocol)."""
    if o.get("bench", True) is False or validate_entry(o):
        return False
    if o.get("kind", "free") == "fixture_part":
        b = o.get("builder") or {}
        return isinstance(b, dict) and bool(b.get("type")) and _builder_registered(str(b["type"]))
    return (o.get("kind", "free") == "free" and bool(o.get("parts")) and isinstance(o.get("mass"), (int, float)))


def _builder_registered(t: str) -> bool:
    try:
        from hoigenbench.sim.objects import base as objbase
        from hoigenbench.sim.scene import _import_builders
        _import_builders()
        return t in objbase.REGISTRY
    except Exception:                                                   # noqa: BLE001
        return False


# ---- geometry facts a planner may need (pure functions of the entry) -------------------------------------------------
def quat_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def part_corners(p: dict) -> np.ndarray:
    """(k, 3) points bounding a part in the object frame (box corners; cylinder / capsule rings; sphere / ellipsoid
    axes boxes): for AABBs and the lowest point."""
    t, s = part_type(p), [float(v) for v in p["size"]]
    if t == "box":
        loc = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * s[:3]
    elif t in ("cylinder", "capsule"):
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        ring = np.c_[np.cos(ang), np.sin(ang), np.zeros(16)] * s[0]
        hz = s[1] + (s[0] if t == "capsule" else 0.0)
        loc = np.r_[ring + [0, 0, s[1]], ring - [0, 0, s[1]], [[0, 0, hz], [0, 0, -hz]]]
    elif t == "sphere":
        loc = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * s[0]
    else:   # ellipsoid
        loc = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * s[:3]
    R = quat_mat(p.get("quat", (1, 0, 0, 0)))
    return np.asarray(p.get("pos", (0, 0, 0)), float) + loc @ R.T


def part_volume(p: dict) -> float:
    t, s = part_type(p), [float(v) for v in p["size"]]
    if t == "box":
        return 8 * s[0] * s[1] * s[2]
    if t == "cylinder":
        return math.pi * s[0] ** 2 * 2 * s[1]
    if t == "capsule":
        return math.pi * s[0] ** 2 * 2 * s[1] + 4 / 3 * math.pi * s[0] ** 3
    if t == "sphere":
        return 4 / 3 * math.pi * s[0] ** 3
    return 4 / 3 * math.pi * s[0] * s[1] * s[2]


def aabb(obj: dict, parts: list[dict] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) of the object's parts in the object frame."""
    P = np.vstack([part_corners(p) for p in (parts if parts is not None else obj["parts"])])
    return P.min(axis=0), P.max(axis=0)


def dims(obj: dict) -> dict:
    """Bounding-box facts: {lo, hi, size (x, y, z extents), largest, smallest, height}."""
    lo, hi = aabb(obj)
    ext = hi - lo
    return {"lo": lo.tolist(), "hi": hi.tolist(), "size": ext.tolist(), "largest": float(ext.max()),
            "smallest": float(ext.min()), "height": float(ext[2])}


def graspable_parts(obj: dict) -> list[dict]:
    """Parts marked graspable (all parts when none is marked)."""
    ps = list(obj.get("parts") or [])
    g = [p for p in ps if p.get("graspable")]
    return g or ps


def part(obj: dict, name_or_role: str) -> dict | None:
    for p in obj.get("parts") or []:
        if p.get("name") == name_or_role or p.get("role") == name_or_role:
            return p
    return None


def feix_types(obj: dict) -> list[int]:
    """The Feix numbers a person uses for this object, natural choice first."""
    out = []
    for g in obj.get("grasps") or obj.get("grasp_types") or []:
        n = g.get("feix") if isinstance(g, dict) else g
        if isinstance(n, int) and n not in out:
            out.append(n)
    return out


def thin_rod(obj: dict) -> bool:
    """The object has a cylinder part of radius <= THIN_ROD_R (the bench's accurate-CCD rule)."""
    return any(part_type(p) == "cylinder" and float((p.get("size") or [1.0])[0]) <= THIN_ROD_R
               for p in obj.get("parts") or [])


def lying_rod_axis(obj: dict, max_elev_deg: float = 30.0):
    """(unit axis, part centre) in the object (body) frame of the largest graspable cylinder / capsule part whose axis
    lies within max_elev_deg of horizontal in the rest pose (support.quat), when the whole object is nearly
    axisymmetric about it (every part within 1.25 x its radius + 1 mm of the axis); else None. Such an object is
    symmetric about that axis: a roll about it is not a change of rest attitude (the bench's placed / released rule,
    2026-11-14)."""
    best = None
    sq = (obj.get("support") or {}).get("quat") or (1.0, 0.0, 0.0, 0.0)
    R_rest = quat_mat(sq)
    for p in obj.get("parts") or []:
        if p.get("graspable") is False or part_type(p) not in ("cylinder", "capsule"):
            continue
        a = quat_mat(p.get("quat") or (1.0, 0.0, 0.0, 0.0))[:, 2]
        if abs(float((R_rest @ a)[2])) > math.sin(math.radians(max_elev_deg)):
            continue
        v = part_volume(p)
        if best is None or v > best[0]:
            best = (v, a / np.linalg.norm(a), np.asarray(p.get("pos") or (0.0, 0.0, 0.0), float),
                    float(p["size"][0]))
    if best is None:
        return None
    _, a, c, r = best
    # the WHOLE object must be (nearly) axisymmetric about that axis: every part within 1.25 x the rod's radius
    # + 1 mm of the axis line (a pen, pencil, straw, battery; not a knife's blade, a mug's body, a brush head)
    lim = 1.25 * r + 0.001

    def radial(x):
        d = np.asarray(x, float) - c
        return float(np.linalg.norm(d - (d @ a) * a))
    for p in obj.get("parts") or []:
        t = part_type(p)
        pos = np.asarray(p.get("pos") or (0.0, 0.0, 0.0), float)
        if t in ("cylinder", "capsule"):
            pa = quat_mat(p.get("quat") or (1.0, 0.0, 0.0, 0.0))[:, 2]
            if abs(float(pa @ a)) > math.cos(math.radians(5.0)):
                ext = radial(pos) + float(p["size"][0])
            else:
                ext = max(radial(x) for x in part_corners(p))
        elif t == "sphere":
            ext = radial(pos) + float(p["size"][0])
        else:
            ext = max(radial(x) for x in part_corners(p))
        if ext > lim:
            return None
    return a, c


def bench_physics(obj: dict) -> dict:
    """The bench's physics overrides for this object (THIN_ROD_PHYSICS for thin rods, else {})."""
    return dict(THIN_ROD_PHYSICS) if thin_rod(obj) else {}


def intents(obj: dict) -> list[str]:
    return [norm_intent(i) for i in (obj.get("intents") or ["lift-hold-place"])]


# ---- bench placement (deterministic per seed; shared by the bench and family dev rigs) -------------------------------
def split_of(seed: int) -> str:
    return ("tuned" if int(seed) in TUNED_SEEDS else "held_out" if int(seed) in HELD_OUT_SEEDS else
            "fresh" if int(seed) in FRESH_SEEDS else "other")


def nominal_yaw_deg(obj: dict, side: str) -> float:
    """The object's yaw on the table for this hand: support.yaw_deg is written for the right hand (object +x = world +x
    at 0 = the subject's right); mirrored for the left (180 - yaw) unless support.mirror_left is false."""
    sup = obj.get("support") or {}
    y = float(sup.get("yaw_deg", 0.0))
    if side == "L" and sup.get("mirror_left", obj.get("kind") != "fixture_part"):     # a mount keeps facing the subject
        y = 180.0 - y
    return y


def placement(obj: dict, side: str, seed: int, *, dxy: float | None = None, yaw_deg: float | None = None) -> dict:
    """Where the bench puts the object for (side, seed): {xy, yaw_deg, dx, dy, dyaw_deg, seed, split}.
    Draws: default_rng(BENCH_RNG_BASE + seed) -> dx, dy ~ U(-dxy, dxy), dyaw ~ U(-yaw, yaw); seed 0 = no perturbation.
    The ranges are the entry's support.range {dxy, yaw_deg} if given, else +-3 cm / +-30 deg."""
    sup = obj.get("support") or {}
    rng_spec = sup.get("range") or {}
    fixture = obj.get("kind") == "fixture_part"
    d = float(dxy if dxy is not None else rng_spec.get("dxy", FIXTURE_DXY if fixture else PERTURB_DXY))
    yw = float(yaw_deg if yaw_deg is not None else rng_spec.get("yaw_deg", 0.0 if fixture else PERTURB_YAW_DEG))
    dzr = float(rng_spec.get("dz", FIXTURE_DZ if fixture else 0.0))
    spot = sup.get("spot") or {}
    base = spot.get(side) if isinstance(spot, dict) else (spot if side == "R" else (-spot[0], spot[1]))
    base = tuple(base) if base is not None else SPOT[side]
    dz = 0.0
    if int(seed) == 0:
        dx = dy = dyaw = 0.0
    else:
        rng = np.random.default_rng(BENCH_RNG_BASE + int(seed))
        dx, dy = (float(v) for v in rng.uniform(-d, d, 2))
        dyaw = float(rng.uniform(-yw, yw))
        if dzr > 0:
            dz = float(rng.uniform(-dzr, dzr))      # 4th draw (fixtures only): the free objects' draws are unchanged
    if side == "L":
        dx = -dx                    # mirrored draws: seed k means the mirror-image start for the left hand
        dyaw = -dyaw
    return {"xy": [float(base[0]) + dx, float(base[1]) + dy], "yaw_deg": nominal_yaw_deg(obj, side) + dyaw,
            "dx": dx, "dy": dy, "dyaw_deg": dyaw, "dz": dz, "seed": int(seed), "split": split_of(seed), "dxy": d,
            "yaw_range": yw}


# ---- the family interface ----------------------------------------------------------------------------------------
@dataclass
class GraspSteps:
    """What a family planner returns for one object, hand and start.

    steps        executor Steps from the hand at rest to "object held, still on its support". Lanes: the arm lane
                 `side` ("R" / "L"), the hand lane f"{side}_hand" (holds that overlap arm motion), "trunk". Names must
                 not start with "bench_" and should start with the side (e.g. "R_reach").
    hold_step    name of a step IN `steps`, lane f"{side}_hand", that keeps the grip while the bench moves the arm and
                 never ends by itself: its `until` must be `hold_until(name)` (the bench raises the flag after the
                 place). None only when `transport` / `place` hold the grip themselves (e.g. a pinch carry that claims
                 the hand).
    release      release(after: str) -> list[Step]: the open + withdraw steps (lane `side`), the first with
                 after=`after` and when=step_over(hold_step) (it claims the hand the hold had). The bench appends Home.
    grasped_step the arm-lane step whose DONE means "held, on the support" (default: the last step of `steps` in
                 lane `side`). The bench's lift starts after it.
    transport    optional transport(name, goal, *, after, T, hold_T) -> Step: an arm-lane step that carries the held
                 object to `goal` (callable ctx -> kin.Pose of the OBJECT frame) and keeps it there hold_T s
                 (None = until the next step). Default: protocol.carry_step (skills.transport.Carry).
    place        optional place(name, spot_xy, yaw_deg, *, after) -> list[Step]: set the object down at its start.
                 Default: protocol.place_steps (skills.transport.Place, upright).
    grasp_type   the Feix number the planner chose; shape: the hand shape (HandShape / SlabShape) for the record;
    regrasp      optional list of Steps run after the pickup and before the bench's lift (a pickup grasp ->
                 task grasp); when given, the last regrasp step in lane `side` is the grasped step;
    actuate      fixtures: actuate(step_name, q_target, *, after, T=None) -> list[Step] moving the joint
                 to q_target (obs extra <obj>_q; the object is the one the GraspSteps were made for; the bench names
                 the steps bench_open / bench_close); default: protocol.default_actuate (a Carry of the handle frame
                 to fixtures.handle_pose_at(q_target));
    meta         what the planner chose (part, height, azimuth, ...): recorded with every trial.
    """
    steps: list
    hold_step: str | None
    release: Callable[[str], list]
    grasped_step: str | None = None
    transport: Callable | None = None
    place: Callable | None = None
    grasp_type: int | None = None
    shape: Any = None
    regrasp: list | None = None
    meta: dict = field(default_factory=dict)
    actuate: Callable | None = None     # fixtures: actuate(step_name, q_target, *, after, T=None) -> list[Step] (lane
                                        # side; DONE when obs extra <obj>_q is within the family's tol of q_target)

    def all_steps(self) -> list:
        return list(self.steps) + list(self.regrasp or [])

    def grasped(self, side: str) -> str:
        if self.regrasp:
            arm = [s.name for s in self.regrasp if s.lane == side]
            if arm:
                return arm[-1]
        if self.grasped_step:
            return self.grasped_step
        arm = [s.name for s in self.steps if s.lane == side]
        if not arm:
            raise ValueError("GraspSteps: no step in the arm lane and no grasped_step")
        return arm[-1]

    def renamed(self, prefix: str) -> "GraspSteps":
        """The same plan with every step name prefixed (`prefix` + name), so one hand can use a family
        twice in one plan (three cans; a door opened and later closed). `after`, Retry targets, hold_step and
        grasped_step follow; `when` / `until` / `skip_if` predicates (which read ctx.blackboard["steps"] by the
        family's original names) see a view in which the original names answer with the renamed steps' status; the
        hold waits for its own release flag, release_key(obj, prefix) (= "grasp_release_<obj>@<prefix>"), instead of
        the shared release_key(obj): set that key to end THIS hold. release / transport / place / actuate return their
        steps the same way (names from the family prefixed, names the caller passes kept). Skills are shared with the
        original: build a fresh GraspSteps for each use and use only the renamed one."""
        import dataclasses
        if not prefix:
            return self
        known = {s.name: prefix + s.name for s in self.all_steps()}
        tag = "@" + prefix

        def view_pred(p):
            return None if p is None else _RenamedPred(p, known, tag)

        def fix(steps, keep=()):
            out = []
            for s in steps:
                if s.name not in known and s.name not in keep:
                    known[s.name] = prefix + s.name
            for s in steps:
                nm = s.name if s.name in keep else known.get(s.name, s.name)
                af = s.after if (s.after in keep or s.after not in known) else known[s.after]
                of = s.on_fail
                if isinstance(getattr(of, "step", None), str) and of.step in known:
                    of = dataclasses.replace(of, step=known[of.step])
                out.append(dataclasses.replace(s, name=nm, after=af, on_fail=of, when=view_pred(s.when),
                                               until=view_pred(s.until), skip_if=view_pred(s.skip_if)))
            return out

        steps = fix(self.steps)
        regrasp = fix(self.regrasp) if self.regrasp else self.regrasp
        rel0, tr0, pl0, ac0 = self.release, self.transport, self.place, self.actuate

        def release(after):
            return fix(rel0(after), keep=(after,))

        def transport(name, goal, *, after, **kw):
            st = tr0(name, goal, after=after, **kw)
            return fix([st], keep=(name, after))[0]

        def place(name, spot_xy, yaw_deg, *, after, **kw):
            sts = pl0(name, spot_xy, yaw_deg, after=after, **kw)
            return fix(sts, keep=tuple(s.name for s in sts) + (after,))

        def actuate(step_name, q_target, *, after, **kw):
            sts = ac0(step_name, q_target, after=after, **kw)
            return fix(sts, keep=tuple(s.name for s in sts) + (after,))

        return dataclasses.replace(
            self, steps=steps, regrasp=regrasp, release=release,
            hold_step=known.get(self.hold_step, self.hold_step) if self.hold_step else self.hold_step,
            grasped_step=known.get(self.grasped_step, self.grasped_step) if self.grasped_step else self.grasped_step,
            transport=transport if tr0 is not None else None, place=place if pl0 is not None else None,
            actuate=actuate if ac0 is not None else None, meta={**self.meta, "renamed_prefix": prefix})

    def check(self, side: str) -> list[str]:
        """Contract problems (empty = fine)."""
        errs = []
        names = [s.name for s in self.all_steps()]
        if len(set(names)) != len(names):
            errs.append("duplicate step names")
        if any(n.startswith(STEP_PREFIX_BENCH) for n in names):
            errs.append("step names starting with 'bench_' are reserved for the bench")
        if self.hold_step is not None:
            hs = [s for s in self.all_steps() if s.name == self.hold_step]
            if not hs:
                errs.append(f"hold_step {self.hold_step!r} is not in steps")
            elif hs[0].lane != f"{side}_hand":
                errs.append(f"hold_step lane {hs[0].lane!r}, expected {side}_hand")
            elif hs[0].until is None:
                errs.append("hold_step has no `until` (use hold_until(name))")
        elif self.transport is None:
            errs.append("hold_step None needs a transport that holds the grip")
        if not callable(self.release):
            errs.append("release must be callable(after) -> list[Step]")
        return errs


def release_key(name: str, prefix: str | None = None) -> str:
    """Blackboard key the bench (or a task plan) sets True when the hold on `name` should end. prefix: the
    per-use key of a GraspSteps.renamed(prefix) hold."""
    return f"grasp_release_{name}" + (f"@{prefix}" if prefix else "")


class _RenamedPred:
    """A predicate of a renamed GraspSteps: evaluated on a view of ctx whose blackboard answers the family's
    original step names with the renamed steps' status, and each "grasp_release_*" key with its per-use "@prefix" key."""

    def __init__(self, pred, known: dict, tag: str):
        self.pred, self.known, self.tag = pred, known, tag

    def __call__(self, ctx) -> bool:
        return self.pred(_RenamedCtx(ctx, self.known, self.tag))

    def __repr__(self) -> str:
        return f"Renamed({self.pred!r}, {self.tag})"


class _BBView(dict):
    """The renamed view of a blackboard; writes go through to the real one."""
    base: dict

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        self.base[k] = v


class _RenamedCtx:
    def __init__(self, c, known: dict, tag: str):
        self._c, self._known, self._tag = c, known, tag

    def __getattr__(self, k):
        if k == "blackboard":
            bb = self._c.blackboard
            st = bb.get("steps", {}) or {}
            v = _BBView({kk: vv for kk, vv in bb.items() if not str(kk).startswith("grasp_release_")})
            v.base = bb
            for kk, vv in list(bb.items()):   # view-only keys (dict.__setitem__), not written through
                if str(kk).startswith("grasp_release_") and str(kk).endswith(self._tag):
                    dict.__setitem__(v, str(kk)[: -len(self._tag)], vv)
            dict.__setitem__(v, "steps", {**st, **{o: st.get(n) for o, n in self._known.items()}})
            return v
        return getattr(self._c, k)


class Flag:
    """Predicate: ctx.blackboard[key] is truthy. Flag(release_key(name)) is what hold steps wait for."""

    def __init__(self, key: str):
        self.key = key

    def __call__(self, ctx) -> bool:
        return bool(ctx.blackboard.get(self.key))

    def __repr__(self) -> str:
        return f"Flag({self.key!r})"


def hold_until(name: str) -> Flag:
    return Flag(release_key(name))


def step_over(name: str) -> Callable:
    """Predicate: the executor's record says step `name` is done / failed / skipped (ctx.blackboard['steps'], written at
    the end of every tick)."""
    return lambda c: c.blackboard.get("steps", {}).get(name) in ("done", "failed", "skipped")


def step_done(name: str) -> Callable:
    return lambda c: c.blackboard.get("steps", {}).get(name) == "done"


# ---- family registry -----------------------------------------------------------------------------------------------
FAMILY_MODULES = ("power", "precision", "flat", "handle", "legacy")


def load_family(name: str):
    """The family module hoigenbench.grasp.families.<name> (or a dotted path 'pkg.mod')."""
    mod = importlib.import_module(name if "." in name else f"hoigenbench.grasp.families.{name}")
    if not hasattr(mod, "_hgb_sha"):            # the code this process runs: hashed when first imported
        f = getattr(mod, "__file__", None)
        mod._hgb_sha = hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12] if f and Path(f).exists() else None
    return mod


def available_families() -> dict[str, Any]:
    """{name: module or the import error string} for every known family file present."""
    out = {}
    for n in FAMILY_MODULES:
        p = PKG / "families" / f"{n}.py"
        if not p.exists():
            continue
        try:
            out[n] = load_family(n)
        except Exception as e:                                          # noqa: BLE001  (a family mid-edit)
            out[n] = f"{type(e).__name__}: {e}"
    return out


def family_version(mod) -> dict:
    """{family, version, sha (first 12 hex of the module file's sha256), grasp_types} for the trial record."""
    sha = getattr(mod, "_hgb_sha", None)
    if sha is None:
        f = getattr(mod, "__file__", None)
        sha = hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12] if f and Path(f).exists() else None
    return {"family": getattr(mod, "FAMILY", None), "version": str(getattr(mod, "VERSION", "0")), "sha": sha,
            "grasp_types": list(getattr(mod, "GRASP_TYPES", []))}


def family_tune(mod, overrides: dict | None = None) -> dict:
    return {**dict(getattr(mod, "TUNE", {}) or {}), **dict(overrides or {})}


def check_family(mod) -> list[str]:
    errs = []
    for a in ("FAMILY", "GRASP_TYPES", "applicable", "grasp_steps"):
        if not hasattr(mod, a):
            errs.append(f"missing {a}")
    if hasattr(mod, "applicable") and not callable(mod.applicable):
        errs.append("applicable is not callable")
    if hasattr(mod, "grasp_steps") and not callable(mod.grasp_steps):
        errs.append("grasp_steps is not callable")
    return errs
