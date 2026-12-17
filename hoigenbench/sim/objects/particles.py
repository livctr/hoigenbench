"""Granular "water": rigid spheres on free joints (`<name>_pNNN`), started settled inside a container.

* `particle_geom_attrs` / `particle_bodies_xml`: the MJCF of a fill (one body + free joint + sphere per particle).
* `settled_positions(...)`: a settled configuration in the container's frame, computed once by a small standalone
  simulation (container walls + particles only) and cached on disk under `data/` (keyed by every input that affects
  it), so building a scene is instant.
* `calibrate_v_p_in(...)`: the settled volume per particle (CONTRACT.md section 4 `particles.v_p`) measured in the
  container it is poured into (surface = half-bulk-packing interface, `bed_surface_height`); `calibrate_v_p(...)`:
  the bulk value, measured by settling
  particles in a wide cylinder and dividing a sphere's volume by the bulk packing fraction.

Bitmask contype 2 / conaffinity 3: particles meet each other, every default (contype 1) geom and the containers'
thin shells (contype 0 / conaffinity 2), but not the bottle's, cup's and cap's solid hand colliders (contype 4 / 8 /
0 without bit 2; see the table in bottle.py).

Particles are FRICTIONLESS (condim 1) and use `priority=2` (above the skin's priority 1 under body `contact: v3`;
every other geom has 0), so their contact parameters govern every contact they make (walls, cup, hands): a "fluid"
that finds its level and pours through a 22 mm mouth without jamming. This is also what
makes the fill affordable: with condim 1 an 800-particle pile converges in a few CG iterations (~1.2 ms/step at rest)
and comes fully to rest, whereas condim 3 with friction 0.15 costs ~19 ms/step (CG never converges) and keeps
jittering at ~0.15 m/s. Stiff contacts (timeconst 2*dt) keep a 0.3 g sphere from sinking into a 1.5 mm wall. The
scene must use the CG (or PGS) solver: Newton factorizes an nv x nv Hessian and takes > 100 ms/step with 800 spheres.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ._geom import f, fv, ring_of_boxes

DATA_DIR = Path(__file__).resolve().parent / "data"

# Contact model of the particles (also used by the calibration and the settle cache, so keep them in one place).
PARTICLE_DEFAULTS = {
    "radius": 0.0035,
    "friction": 0.0,                  # frictionless: water (and condim 1 is ~15x cheaper than condim 3, see above)
    "condim": 1,
    "solref": (0.004, 1.0),
    "solimp": (0.95, 0.99, 0.001),
    "margin": 0.0,
    "rgba": (0.25, 0.5, 0.95, 1.0),
    "density_water": 1000.0,          # each particle weighs the water it stands for: m = density_water * v_p
}


# Damping ratio of the particles' contacts (the particles have priority, so this governs particle-particle AND
# particle-wall contacts). Default 1. The water leaking out of a hand-held bottle was the CG solver stopping at its
# iteration cap (fixed by iterations 300 in tasks/drink_water/task.yaml), not the contacts: ratio 2-3 only cut the
# loss from 9-92 to 4-20 particles and packs the poured bed denser (v_p would need a re-fit). $HGB_WATER_DAMPRATIO
# overrides it, for experiments.
WATER_DAMPRATIO = 1.0


def water_dampratio() -> float:
    return float(os.environ.get("HGB_WATER_DAMPRATIO", WATER_DAMPRATIO))


def particle_geom_attrs(p: dict) -> str:
    sr, si = p["solref"], p["solimp"]
    sr = (sr[0], water_dampratio())
    return (
        f'type="sphere" size="{f(p["radius"])}" condim="{p["condim"]}" friction="{f(p["friction"])} 0.005 0.0001" '
        f'solref="{fv(sr)}" solimp="{fv(si)}" priority="2" margin="{f(p["margin"])}" rgba="{fv(p["rgba"])}" '
        f'contype="2" conaffinity="3" group="1"'
    )


def particle_names(prefix: str, n: int) -> list[str]:
    width = max(3, len(str(n - 1)))
    return [f"{prefix}_p{i:0{width}d}" for i in range(n)]


def particle_bodies_xml(names: Sequence[str], world_pos: np.ndarray, mass: float, p: dict) -> str:
    """One <body> per particle (free joint named like the body, geom named like the body)."""
    ga = particle_geom_attrs(p)
    drag = float(os.environ.get("HGB_WATER_DRAG", 0.0))   # dev opt-in: velocity damping on the free joints (0 = off)
    jnt = (f'<joint name="{{name}}" type="free" damping="{drag:g}"/>' if drag > 0 else '<freejoint name="{name}"/>')
    out = []
    for name, x in zip(names, world_pos):
        out.append(
            f'<body name="{name}" pos="{fv(x)}">{jnt.format(name=name)}'
            f'<geom name="{name}" {ga} mass="{f(mass)}"/></body>'
        )
    return "\n".join(out)


# ---- initial packing -----------------------------------------------------------------------------------------------

def random_in_cylinder(n: int, r: float, r_in: float, z0: float, packing: float = 0.30,
                       rng: np.random.Generator | None = None) -> np.ndarray:
    """`n` non-overlapping sphere centres placed at random (random sequential addition, loose: `packing`) in a
    cylinder of inner radius r_in above the floor z0 (container frame). Settling a loose random stack gives a random
    (poured-like) packing; a lattice start would stay crystalline (frictionless spheres cannot rearrange)."""
    rng = rng or np.random.default_rng(0)
    lim = r_in - 1.05 * r
    height = n * (4.0 / 3.0 * math.pi * r ** 3) / (packing * math.pi * lim * lim)
    dmin2 = (2.04 * r) ** 2
    cell = 2.04 * r
    grid: dict[tuple[int, int, int], list[int]] = {}
    pts = np.zeros((n, 3))
    k = 0
    tries = 0
    while k < n:
        tries += 1
        if tries > 200 * n:
            height *= 1.2           # too dense: grow the column and keep going
            tries = 0
        x, y = rng.uniform(-lim, lim, 2)
        if x * x + y * y > lim * lim:
            continue
        z = z0 + 1.02 * r + rng.uniform(0.0, height)
        c = (int(x // cell), int(y // cell), int(z // cell))
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.get((c[0] + dx, c[1] + dy, c[2] + dz), ()):
                        q = pts[j]
                        if (q[0] - x) ** 2 + (q[1] - y) ** 2 + (q[2] - z) ** 2 < dmin2:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            pts[k] = (x, y, z)
            grid.setdefault(c, []).append(k)
            k += 1
    return pts[np.argsort(pts[:, 2])]


# ---- standalone settling -------------------------------------------------------------------------------------------

def _settle(container_xml: str, init_pos: np.ndarray, mass: float, p: dict, seconds: float, dt: float,
            solver: str = "CG") -> tuple[np.ndarray, dict]:
    import mujoco

    names = particle_names("s", len(init_pos))
    xml = (
        f'<mujoco><option timestep="{f(dt)}" solver="{solver}" iterations="100"/>'
        f'<size memory="512M"/><worldbody>{container_xml}'
        f'{particle_bodies_xml(names, init_pos, mass, p)}</worldbody></mujoco>'
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    n_steps = int(round(seconds / dt))
    vmax = []
    for k in range(n_steps):
        mujoco.mj_step(m, d)
        if k > n_steps * 0.6:          # damp the tail of the settle so it ends at rest
            d.qvel[:] *= 0.98
        if (k + 1) % int(round(0.25 / dt)) == 0:
            vmax.append(float(np.abs(d.qvel.reshape(-1, 6)[:, :3]).max()))
    qpos = d.qpos.reshape(-1, 7)[:, :3].copy()
    return qpos, {"vmax_per_0.25s": vmax, "ncon": int(d.ncon)}


def _cache_path(kind: str, key: dict) -> Path:
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:12]
    return DATA_DIR / f"{kind}_{h}.npz"


def _atomic_save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    os.close(fd)
    np.savez(tmp, **arrays)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def settled_positions(kind: str, key: dict, container_xml: Callable[[], str], init_pos: Callable[[], np.ndarray],
                      mass: float, p: dict, seconds: float = 2.5, dt: float = 0.002) -> np.ndarray:
    """Settled particle centres (container frame), from the cache or by simulating the fill in its container once.
    `key` must hold every number that affects the result (geometry, count, contact parameters)."""
    full_key = {"kind": kind, **key, "mass": mass, "p": {k: v for k, v in p.items() if k != "rgba"},
                "seconds": seconds, "dt": dt, "v": 3}
    path = _cache_path(kind, full_key)
    from .base import note_data_file
    note_data_file(path)                       # init cache key: read below, or written then used
    if path.exists():
        with np.load(path) as z:
            return z["pos"].copy()
    pos, info = _settle(container_xml(), init_pos(), mass, p, seconds, dt)
    _atomic_save(path, pos=pos, key=json.dumps(full_key, sort_keys=True, default=float),
                 info=json.dumps(info))
    return pos


# ---- v_p calibration -----------------------------------------------------------------------------------------------

def bulk_packing(pos: np.ndarray, r: float, R: float, z_floor: float) -> float:
    """Packing fraction of a settled bed in a cylinder (radius R, floor z_floor): sphere volume inside a test
    cylinder that stays 3 radii away from the wall, the floor and the bed's top surface (exact sphere-slab caps)."""
    z = pos[:, 2]
    ztop = np.sort(z)[-max(1, int(0.05 * len(z))):].mean()
    zlo, zhi = z_floor + 4 * r, ztop - 3 * r
    rho = np.hypot(pos[:, 0], pos[:, 1])
    sel = rho < R - 3 * r - r   # whole sphere inside the test radius
    zs = z[sel]

    def cap(h):
        h = np.clip(h, 0.0, 2 * r)
        return math.pi * h * h * (3 * r - h) / 3

    vol = cap(zhi - (zs - r)) - cap(zlo - (zs - r))
    return float(vol.sum() / (math.pi * (R - 4 * r) ** 2 * (zhi - zlo)))


def calibrate_v_p(radius: float, n: int = 1800, R: float = 0.06, p: dict | None = None, seconds: float = 3.0,
                  dt: float = 0.002) -> dict:
    """Settle `n` particles in a wide cylinder (inner radius R) and measure v_p = sphere volume / bulk packing."""
    p = {**PARTICLE_DEFAULTS, **(p or {}), "radius": radius}
    wall = 0.003
    ga = (f'contype="1" conaffinity="1" condim="4" friction="1 0.01 0.001" solref="0.004 1" '
          f'solimp="0.95 0.99 0.001"')
    walls = ring_of_boxes("cal_wall", (R, 0.0), (R, 0.5), wall, 32, ga, extend=0.002)
    container = (f'<geom name="cal_floor" type="box" size="{f(R + 0.01)} {f(R + 0.01)} 0.01" pos="0 0 -0.01" {ga}/>'
                 + "".join(walls))
    init = random_in_cylinder(n, radius, R, 0.0)
    v_s = 4.0 / 3.0 * math.pi * radius ** 3
    mass = p["density_water"] * v_s / 0.6
    pos, info = _settle(container, init, mass, p, seconds, dt)
    phi = bulk_packing(pos, radius, R, 0.0)
    return {"radius": radius, "n": n, "R": R, "phi": phi, "v_p": v_s / phi, "settle": info}


# ---- fill height of a settled bed / v_p calibrated in the container itself -------------------------------------

def bed_surface_height(pos_local: np.ndarray, r: float, profile, dz: float = 0.0005) -> tuple[float, float]:
    """Visible surface of a settled bed in an axisymmetric container (positions in the container frame, all inside):
    the height above the floor where the packing fraction (exact sphere-slab volumes / slab area) falls to half its
    bulk value. Returns (height above the interior floor, bulk packing)."""
    prof = np.asarray(profile, float)
    z0 = prof[0, 0]
    z = pos_local[:, 2]
    edges = np.arange(z0, z.max() + r + dz, dz)

    def below(h):  # sphere volume below absolute height h, per sphere
        x = np.clip(h - (z - r), 0.0, 2 * r)
        return math.pi * x * x * (3 * r - x) / 3

    vol = np.array([below(edges[i + 1]) - below(edges[i]) for i in range(len(edges) - 1)]).sum(axis=1)
    zc = 0.5 * (edges[1:] + edges[:-1])
    area = math.pi * np.interp(zc, prof[:, 0], prof[:, 1]) ** 2
    phi = vol / (area * dz)
    top = z.max()
    bulk_sel = (zc > z0 + 3 * r) & (zc < top - 3 * r)
    phi_b = float(np.median(phi[bulk_sel])) if bulk_sel.sum() > 3 else float(np.max(phi))
    idx = np.nonzero(phi >= 0.5 * phi_b)[0]
    return float(zc[idx[-1]] - z0), phi_b


def calibrate_v_p_in(container_geoms_xml: str, profile, n: int, r: float, p: dict | None = None,
                     seconds: float = 3.0, dt: float = 0.002, extend_to: float = 0.5) -> dict:
    """Settle `n` particles (random loose start, poured-like) in a static container given as world geoms whose
    interior is `profile` (the container's own walls must reach high enough for the loose start, see `extend_to`)
    and measure v_p = V(surface height) / n."""
    from ._geom import profile_volume
    p = {**PARTICLE_DEFAULTS, **(p or {}), "radius": r}
    prof = np.asarray(profile, float)
    r_min = float(prof[:, 1].min())
    init = random_in_cylinder(n, r, r_min, prof[0, 0], packing=0.25)
    if init[:, 2].max() > extend_to:
        raise ValueError("loose start higher than the container walls")
    mass = p["density_water"] * (4.0 / 3.0 * math.pi * r ** 3) / 0.62
    pos, info = _settle(container_geoms_xml, init, mass, p, seconds, dt)
    h, phi_b = bed_surface_height(pos, r, prof)
    V = profile_volume(np.array([[prof[0, 0], prof[0, 1]], *[row for row in prof[1:] if row[0] < prof[0, 0] + h]],
                                float).tolist() + [[prof[0, 0] + h, float(np.interp(prof[0, 0] + h, prof[:, 0], prof[:, 1]))]])
    return {"n": n, "h": h, "phi_bulk": phi_b, "V": V, "v_p": V / n, "settle": info}
