"""Scene model: the objects as a policy can know them, from info / obs / the scene XML copy.

    scene = SceneModel(info)            # once: constants, object kinds, geometry profiles, masses from the XML copy
    scene.update(obs)                   # every tick: poses, velocities, contacts
    b = scene.obj("bottle")             # ObjectView
    b.base, b.axis, b.height, b.radius_at(0.05), b.mass, b.kind ("cylinder" | "cone" | "cap" | "box" | ...)
    scene.table_z, scene.support_z(xy)  # the surface an object rests on at xy
    scene.contact_force("RightHandIndex4", "cap")  -> N (0 if none)
    scene.touching(prefix="RightHand", obj="cup", min_N=0.5) -> list of link names
    scene.fill_fraction("cup")          # water height / inner height, as the rubric computes it
    scene.particles_inside("cup"), scene.particles_in_flight("cup")

Geometry comes from `info["constants"]["objects"]` when the task publishes it (radius, height, shoulder_z,
interior_profile, ...) and otherwise from the collision geoms of the XML copy (bounding radius about the object's
up axis, binned along it). Masses from the XML copy (body_mass of the object's subtree, a separate free body such as a
cap excluded; a container's contents by particle count x particle mass, updated every tick when the scene has
particles). Nothing is read from the live simulation beyond obs.

Outer profiles from the constants (descriptive): a container's wall = outer radius - inner radius at the top
(an 80 mm cup with a 3 mm wall: 30 mm at the base and 35 mm at the rim); a bottle is its radius up to shoulder_z,
then the interior profile + wall over the shoulder, never under the neck radius, up to its height.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ObjectView:
    name: str
    kind: str                                  # "cylinder", "cone", "cap", "box", "sphere", "unknown"
    mass: float                                # kg, object + current contents estimate
    height: float
    profile: np.ndarray                        # (k, 2) [[h, r], ...] outer radius along the up axis from the base
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))      # frame origin (base centre for containers)
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0]))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(6))
    extra: dict = field(default_factory=dict)  # task-published facts (interior_profile, shoulder_z, ...)
    mass_empty: float = 0.0                    # kg, the object without particles
    source: str = "constants"                  # where the geometry came from: "constants" | "xml"

    @property
    def axis(self) -> np.ndarray:
        w, x, y, z = self.quat
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])

    @property
    def R(self) -> np.ndarray:
        """World rotation of the object frame."""
        w, x, y, z = self.quat
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    @property
    def base(self) -> np.ndarray:
        return self.pos

    @property
    def top(self) -> np.ndarray:
        return self.pos + self.axis * self.height

    def radius_at(self, h: float) -> float:
        return float(np.interp(h, self.profile[:, 0], self.profile[:, 1]))

    @property
    def radius(self) -> float:
        """The widest outer radius."""
        return float(np.max(self.profile[:, 1]))

    @property
    def tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.axis[2], -1.0, 1.0))))

    def speed(self) -> float:
        return float(np.linalg.norm(self.vel[:3]))

    def to_local(self, p_world) -> np.ndarray:
        return (np.asarray(p_world, float) - self.pos) @ self.R

    def to_world(self, p_local) -> np.ndarray:
        return self.pos + np.asarray(p_local, float) @ self.R.T


def _volume_to(prof: np.ndarray, h: float) -> float:
    """Interior volume of a [[z, r], ...] profile from its bottom up to height h above it (frustums)."""
    z, r = prof[:, 0], prof[:, 1]
    zz = z[0] + min(max(h, 0.0), z[-1] - z[0])
    V = 0.0
    for i in range(len(z) - 1):
        if zz <= z[i]:
            break
        z1 = min(zz, z[i + 1])
        rb = np.interp(z1, z, r)
        V += math.pi * (z1 - z[i]) * (r[i] ** 2 + r[i] * rb + rb ** 2) / 3.0
    return V


def height_for_volume(prof: np.ndarray, V: float) -> float:
    """Water height above the profile's bottom holding volume V (bisection on the frustum volume)."""
    H = float(prof[-1, 0] - prof[0, 0])
    if V <= 0:
        return 0.0
    if V >= _volume_to(prof, H):
        return H
    lo, hi = 0.0, H
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _volume_to(prof, mid) < V:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class SceneModel:
    def __init__(self, info: dict, model=None):
        self.info = info
        self.constants = info["constants"]
        # A standing scene may have no table (scrub_toilet, toilet_flush): the floor is then the support (C, 11-15).
        _tab = self.constants.get("table") or {}
        self.table_z = float(_tab.get("z_top", 0.0))
        self.table_poly = np.asarray(_tab.get("polygon", []), float)
        self.names: list[str] = list(info["object_names"])
        self._m = model
        part = self.constants.get("particles") or {}
        self.v_p = float(part.get("v_p", 0.0) or 0.0)
        self.particle_mass = float(part.get("mass_each", 0.0) or 0.0)
        self.objects: dict[str, ObjectView] = {n: self._describe(n) for n in self.names}
        self.contacts: list[dict] = []
        self.particles = None
        self.t = 0.0

    # -- construction -------------------------------------------------------------------------------------------
    def _model(self):
        if self._m is None:
            import mujoco
            self._m = mujoco.MjModel.from_xml_path(self.info["scene_xml_path"])
        return self._m

    def _xml_mass(self, name: str) -> float | None:
        """Subtree mass of the object's body in the XML copy, minus child bodies that are other logged objects."""
        try:
            m = self._model()
            b = m.body(name).id
        except Exception:
            return None
        mass = float(m.body_subtreemass[b])
        for o in self.names:
            if o == name:
                continue
            try:
                ob = m.body(o).id
            except KeyError:
                continue
            p = ob
            while p != 0:
                p = int(m.body_parentid[p])
                if p == b:
                    mass -= float(m.body_subtreemass[ob])
                    break
        return mass

    def _describe(self, name: str) -> ObjectView:
        """Kind, mass and radius profile for `name` from the constants, else from the XML copy."""
        c = dict((self.constants.get("objects") or {}).get(name, {}))
        prof, height, kind = None, None, None
        if "R_cap" in c:                                           # a screw cap
            R, h = float(c["R_cap"]), float(c.get("height", 0.016))
            prof, height, kind = np.array([[0.0, R], [h, R]]), h, "cap"
        elif "outer_radius" in c and ("rim_z" in c or "height" in c):   # an open container (cup)
            height = float(c.get("rim_z", c.get("height")))
            r_top = float(c["outer_radius"])
            ip = c.get("interior_profile")
            if ip:
                wall = r_top - float(ip[-1][1])
                r_bot = float(ip[0][1]) + wall
            else:
                r_bot = float(c.get("outer_radius_bottom", r_top))
            prof = np.array([[0.0, r_bot], [height, r_top]])
            kind = "cone" if abs(r_top - r_bot) > 1e-4 else "cylinder"
        elif "radius" in c and "height" in c:                      # a bottle / cylinder
            R, height = float(c["radius"]), float(c["height"])
            sh = c.get("shoulder_z")
            ip = c.get("interior_profile")
            if sh is not None and ip:
                wall = max(R - float(ip[0][1]), 0.0)
                rn = float(c.get("neck_radius", 0.0))
                pts = [[0.0, R], [float(sh), R]]
                for z, r in ip:
                    if z > float(sh) + 1e-6:
                        pts.append([float(z), max(float(r) + wall, rn)])
                if pts[-1][0] < height:
                    pts.append([height, max(rn, pts[-1][1])])
                prof = np.array(pts)
            else:
                prof = np.array([[0.0, R], [height, R]])
            kind = "cylinder"
        source = "constants"
        if prof is None:
            prof, height, kind = self._from_xml(name)
            source = "xml"
        m_xml = self._xml_mass(name)
        mass = float(m_xml) if m_xml is not None else float(c.get("mass", 0.0)) + float(c.get("fill_as_mass", 0.0) or 0.0)
        return ObjectView(name=name, kind=kind, mass=mass, height=float(height), profile=np.asarray(prof, float),
                          extra=c, mass_empty=mass, source=source)

    def _from_xml(self, name: str):
        """Bounding profile about the body's local z from its subtree's collision geoms (boxes, capsules, cylinders,
        spheres, meshes; at the model's default pose): 12 bins along z, the largest radial extent in each."""
        import mujoco
        m = self._model()
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        try:
            b0 = m.body(name).id
        except KeyError:
            return np.array([[0.0, 0.02], [0.05, 0.02]]), 0.05, "unknown"
        others = {m.body(o).id for o in self.names if o != name and _has_body(m, o)}
        p0, R0 = d.xpos[b0].copy(), d.xmat[b0].reshape(3, 3).copy()
        pts = self._geom_points(m, d, b0, others, p0, R0, collide_only=True)
        if not pts:                                # e.g. a body colliding only through explicit pairs (a free cap)
            pts = self._geom_points(m, d, b0, others, p0, R0, collide_only=False)
        if not pts:
            return np.array([[0.0, 0.02], [0.05, 0.02]]), 0.05, "unknown"
        return self._finish_profile(np.vstack(pts))

    def _geom_points(self, m, d, b0, others, p0, R0, collide_only: bool) -> list:
        import mujoco
        pts = []
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            # in the subtree of b0, not of another logged object
            p, inside = b, False
            while True:
                if p in others:
                    break
                if p == b0:
                    inside = True
                    break
                if p == 0:
                    break
                p = int(m.body_parentid[p])
            if not inside or (collide_only and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) == 0):
                continue
            c, Rg, s, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], int(m.geom_type[g])
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                loc = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * s
            elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
                ring = np.c_[np.cos(ang), np.sin(ang), np.zeros(8)] * s[0]
                ext = s[1] + (s[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)
                loc = np.r_[ring + [0, 0, ext], ring - [0, 0, ext]]
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                loc = np.array([[s[0], 0, 0], [-s[0], 0, 0], [0, s[0], 0], [0, -s[0], 0], [0, 0, s[0]], [0, 0, -s[0]]])
            elif t == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(m.geom_dataid[g])
                a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                loc = m.mesh_vert[a:a + n]
            else:
                continue
            pts.append((c + loc @ Rg.T - p0) @ R0)
        return pts

    def _finish_profile(self, P):
        z0, z1 = float(P[:, 2].min()), float(P[:, 2].max())
        rho = np.hypot(P[:, 0], P[:, 1])
        edges = np.linspace(z0, z1, 13)
        prof = []
        for i in range(12):
            sel = (P[:, 2] >= edges[i] - 1e-9) & (P[:, 2] <= edges[i + 1] + 1e-9)
            if sel.any():
                prof.append([0.5 * (edges[i] + edges[i + 1]) - max(z0, 0.0), float(rho[sel].max())])
        prof = np.array(prof)
        prof = np.r_[[[0.0, prof[0, 1]]], prof, [[z1 - max(z0, 0.0), prof[-1, 1]]]]
        r = prof[:, 1]
        kind = "cylinder" if (r.max() - r.min()) < 0.1 * r.max() else "cone"
        return prof, z1 - max(z0, 0.0), kind

    # -- per tick -------------------------------------------------------------------------------------------------
    def update(self, obs: dict) -> None:
        for i, n in enumerate(self.names):
            o = self.objects[n]
            o.pos = np.asarray(obs["obj_pos"][i], float)
            o.quat = np.asarray(obs["obj_quat"][i], float)
            o.vel = np.asarray(obs["obj_vel"][i], float)
        self.contacts = obs["contacts"]
        self.particles = obs.get("particles")
        self.t = float(obs.get("t", 0.0))
        if self.particles is not None and len(self.particles) and self.particle_mass > 0:
            for n, o in self.objects.items():
                if "interior_profile" in o.extra:
                    o.mass = o.mass_empty + self.particles_inside(n) * self.particle_mass

    def obj(self, name: str) -> ObjectView:
        return self.objects[name]

    def contact_force(self, a: str, b: str) -> float:
        return float(sum(c["force"] for c in self.contacts if {c["a"], c["b"]} == {a, b}))

    def touching(self, prefix: str, obj: str, min_N: float = 0.5) -> list[str]:
        out = []
        for c in self.contacts:
            x, y = c["a"], c["b"]
            link = x if y == obj else y if x == obj else None
            if link is not None and link.startswith(prefix) and c["force"] >= min_N:
                out.append(link)
        return sorted(set(out))

    def in_table(self, xy) -> bool:
        if len(self.table_poly) < 3:
            return True
        return _point_in_polygon(np.asarray(xy, float)[:2], self.table_poly)

    def support_z(self, xy) -> float:
        """Height of the surface under xy (the table top inside its polygon, else the floor)."""
        return self.table_z if self.in_table(xy) else 0.0

    # -- containers and particles ---------------------------------------------------------------------------------
    def _interior(self, container: str) -> np.ndarray:
        ip = self.objects[container].extra.get("interior_profile")
        if not ip:
            raise ValueError(f"{container!r} publishes no interior_profile")
        p = np.asarray(ip, float)
        return p[np.argsort(p[:, 0], kind="stable")]

    def inside_mask(self, container: str, points=None, margin: float = 0.0) -> np.ndarray:
        """(N,) bool: particles (or `points`) inside the container's interior profile (its own frame)."""
        P = self.particles if points is None else points
        if P is None or len(P) == 0:
            return np.zeros(0, bool)
        prof = self._interior(container)
        loc = self.objects[container].to_local(np.asarray(P, float))
        z = loc[:, 2]
        r = np.interp(np.clip(z, prof[0, 0], prof[-1, 0]), prof[:, 0], prof[:, 1])
        return (z >= prof[0, 0] - margin) & (z <= prof[-1, 0] + margin) & (np.hypot(loc[:, 0], loc[:, 1]) <= r + margin)

    def particles_inside(self, container: str) -> int:
        return int(self.inside_mask(container).sum())

    def fill_fraction(self, container: str) -> float:
        """Water height / inner height, from the in-container volume (count x v_p) through the interior profile:
        the rubric's fill predicate (fill_at). The inner height is the constants' `inner_height`
        when published, else the profile's height. 0 without particles."""
        n = self.particles_inside(container)
        if n == 0 or self.v_p <= 0:
            return 0.0
        prof = self._interior(container)
        H = float(self.objects[container].extra.get("inner_height", prof[-1, 0] - prof[0, 0]))
        return float(height_for_volume(prof, n * self.v_p) / H)

    def volume_fraction(self, container: str) -> float:
        """In-container particle volume / interior volume (V_cup or V_interior when published)."""
        e = self.objects[container].extra
        V = float(e.get("V_cup", e.get("V_interior", 0.0)) or 0.0)
        if V <= 0:
            prof = self._interior(container)
            V = _volume_to(prof, prof[-1, 0] - prof[0, 0])
        return float(self.particles_inside(container) * self.v_p / V) if V > 0 else 0.0

    def particles_in_flight(self, container: str, above: float = 0.25, margin: float = 0.01) -> int:
        """Particles over the container's mouth and above its rim, within `above` m (falling toward it): what a pour
        has released but the container has not yet received (for closing a pour loop on fill + in flight)."""
        P = self.particles
        if P is None or len(P) == 0:
            return 0
        o = self.objects[container]
        prof = self._interior(container)
        loc = o.to_local(np.asarray(P, float))
        z = loc[:, 2]
        top = prof[-1, 0]
        return int(((z > top) & (z < top + above) & (np.hypot(loc[:, 0], loc[:, 1]) <= prof[-1, 1] + margin)).sum())


def _has_body(m, name: str) -> bool:
    try:
        m.body(name)
        return True
    except KeyError:
        return False


def _point_in_polygon(p, poly) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xin:
                inside = not inside
    return inside
