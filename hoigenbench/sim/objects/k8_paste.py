"""Pastes (2026-11-21, "computed material state") as a COMPUTED plant state, like the
bath level (bathtub.py), for ADL-010 spread_jam (the jam film). New file; scene.py discovers it; no other task uses it.

`k8_jam_film_jar`: e6_jam_jar's glass jar, thread and lid (e6_jam.py pieces, reused unchanged) with the jam as a
computed volume instead of particles:

    - name: jar
      type: k8_jam_film_jar
      on_table: [x, y]
      params: {bed_top: 0.084, film: {tool_geom: knife_blade, target_geom: bread_slab}}

What the jam is (JamFilmHook): a volume bookkeeping with four stores, conserved to round-off at every step
(jar + on the tool + film on the bread + spilled = the jar's initial jam):
  * IN THE JAR: a level fill of the jar's inner cylinder (r_in) from the glass base to the surface z_s = base +
    V_jar / (pi r_in^2) (jar frame). Its visible geom (`<name>_jambed`, the initial fill) has NO contact (contype 0 /
    conaffinity 0): nothing collides with the jam, nothing is pushed by it; it carries the jam's mass.
  * ON THE TOOL (`tool_geom`, a box: the knife's blade): each of its two flat faces is sampled on a `pitch` grid. A
    sample is IMMERSED while it lies inside the jar's inner radius and below z_s. While immersed it records the jam
    column above its face, D = max over the immersion of (z_s - z) x cos(theta) (theta = the face normal's angle from up;
    a face that points down records 0: it cannot lift anything). When it leaves the jam its face keeps
        carried = min(D, h_heap(x_edge), h_slide(theta))
    and that volume (carried x the sample's area) moves from the jar to the face's load. A loaded sample that dips
    again first returns its share to the jar. Each face's load is one pool spread over its loaded samples (the
    footprint); its mean layer h = V_face / A_footprint.
  * SPILL (the loss law, every step): a face's layer holds while rho g h x s(theta) <= tau_y, s = sin(theta) for a face
    pointing up (shear on an incline) and 1 for a face pointing down (the whole weight hangs on the yield surface);
    the excess above h_slide(theta) = tau_y / (rho g s) leaves the tool as spill (counted, not placed anywhere).
  * FILM ON THE BREAD (`target_geom`, a box: its +z face, rastered in `cell` squares): a loaded face transfers jam to
    the bread only when ALL hold in that physics step: (1) MuJoCo has a contact between the tool geom and the target
    geom (the blade really touches the bread), (2) the loaded face points toward the bread (normal . bread normal < 0),
    (3) the sample lies over the top face, within the layer's reach (gap above the top <= h), (4) the sample has SLID over
    the bread by at least one raster cell since its last transfer, within reach (its slide anchor in the bread frame; the
    anchor resets whenever the sample leaves reach, so a lift-off and touch-down elsewhere is not a slide). It then lays
    the regular film h_f over the area it swept (pitch x the slide) in the cell it reached, where that cell holds less
    than h_f, never more than the face carries. A press without sliding, and jitter under one cell, lay nothing; a cell
    already at h_f takes nothing.
It applies NO force and writes NOTHING in MuJoCo's model or data (read-only: geom / body poses and the contact list);
time and scripts cannot fire it: every transfer needs the tool's pose in the jam, or the tool's contact and sliding on
the bread. Only the declared tool geom carries jam (a finger, a spoon or the handle never does).

Logged (extra/<name>_jam_*): load_ml (on the tool, both faces), film_ml (on the bread), spill_ml, jar_ml, picked_ml
(cumulative lifted from the jar), level_m (z_s, jar frame), cover (share of the bread's top area with film >= h_thin),
balance_ml (conservation error, ~0).

Numbers ([V] seen at the source, [S] standard result, [D] derived, [C] chosen):
* tau_y 190 Pa [V: Peinado et al. 2012, J. Food Eng. 113(3):365-373, Table 2: 50 Brix strawberry spreads, Herschel-
  Bulkley yield stress 7-190 Pa; task.yaml's jam already uses the 190 Pa; jar jam 590-970 Pa (Thermo Fisher V-272)
  would hold MORE]; density 1350 kg/m^3 [V]; g 9.81. a = tau_y / (rho g) = 14.3 mm [D].
* h_heap(x) = sqrt(2 a x), x = the sample's distance to the nearest edge of the face [S: the perfectly plastic heap
  profile of a yield-stress material on a plane (Nye 1951; Coussot, Proust & Ancey 1996, J. Non-Newtonian Fluid
  Mech. 66:55-70, "Rheological interpretation of deposits of yield stress fluids")]: a 20 mm blade holds at most
  sqrt(a x 20 mm) = 16.9 mm at its middle.
* h_slide(theta) = tau_y / (rho g sin theta) [S: the critical thickness of a yield-stress layer on an incline, Coussot
  1997 "Mudflow rheology and dynamics" / Coussot, Proust & Ancey 1996]; for a face pointing down, tau_y / (rho g) [D].
* h_f = the regular layer a person spreads, 8 g a slice, over the target's top area; h_thin = the thin layer, 4 g
  [V: FSANZ, Spreads measures program data tables (AUSNUT, July 2011, n 36 for jam): jam thin 4 g (2-7), regular 8 g
  (3-15), thick 15 g (10-19) a slice; foodstandards.gov.au .../foodmeasures/Spreads-measures-program-data-tables];
  for the 121 x 108 mm slice: h_f = 8 / (1.35 x 13068 mm^2) = 0.453 mm, h_thin = 0.227 mm [D].
* the jar's jam surface 84 mm above the jar's base (4 mm below the lid's seat, a newly opened jar; e6_jam.py's
  headspace note) = pi (27 mm)^2 x 78 mm = 179 mL [D]; pitch 1 mm (blade samples) and cell 1 mm (bread raster) [C: numerical].
Limits: the jam exerts no force (a blade moving through
real jam meets <~1 N: Bingham plate drag ~10 tau_y A); the jar's surface stays level (a dip's hole refills at once); jam
transfers only tool -> bread (wiping the blade on the plate keeps the load); spilled jam is counted, not placed; the
film is not drawn (the logged raster is the state); inertial shedding is ignored (a 5 mm layer needs > 2.9 g to shed).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import thread as T
from ._geom import f, fv, quat_to_mat
from .base import BuildContext, Hook, ObjectParts, register
from .e6_jam import GLASS, LID_RGBA, PROP_BITS, jar_geometry, jar_glass_geoms

G = 9.81
FILM = {"tool_geom": "knife_blade", "target_geom": "bread_slab", "tau_y_Pa": 190.0, "density": 1350.0,
        "regular_g": 8.0, "thin_g": 4.0, "target_area_m2": 0.121 * 0.108, "pitch": 0.001, "cell": 0.001}
FILM_REFS = [
    "tau_y 190 Pa: Peinado et al. 2012, J. Food Eng. 113(3):365-373, Table 2 (50 Brix strawberry spreads, 7-190 Pa) [V]",
    "density 1.35 g/mL [V]",
    "heap profile h = sqrt(2 tau_y x / (rho g)): Nye 1951; Coussot, Proust & Ancey 1996, J. Non-Newt. Fluid Mech. "
    "66:55-70 [S]",
    "slide law h_c = tau_y / (rho g sin theta): Coussot 1997, Mudflow rheology and dynamics; Coussot et al. 1996 [S]",
    "film: FSANZ Spreads measures program data tables (AUSNUT 2011, jam n 36): thin 4 g, regular 8 g, thick 15 g a "
    "slice [V]",
]


def _face_samples(hx: float, hy: float, hz: float, pitch: float):
    nx, ny = max(1, int(round(2 * hx / pitch))), max(1, int(round(2 * hy / pitch)))
    xs = -hx + (np.arange(nx) + 0.5) * (2 * hx / nx)
    ys = -hy + (np.arange(ny) + 0.5) * (2 * hy / ny)
    X, Y = (a.ravel() for a in np.meshgrid(xs, ys, indexing="ij"))
    edge = np.minimum(hy - np.abs(Y), hx - np.abs(X))
    S = np.stack([np.stack([X, Y, np.full_like(X, hz)], 1), np.stack([X, Y, np.full_like(X, -hz)], 1)])
    return S, edge, (2 * hx / nx) * (2 * hy / ny)


class JamFilmHook(Hook):
    """The computed jam: jar volume -> tool load (dip) -> bread film (contact + sliding), spill by the
    yield-stress slide law. Read-only on MuJoCo's state; no force."""

    SIGN = (1.0, -1.0)                                       # face 0 = the box's +z face, face 1 = its -z face

    def __init__(self, jar: str, c: dict, r_in: float, base: float, z0: float):
        self.jar, self.c = jar, dict(c)
        self.r_in, self.base, self.z0 = float(r_in), float(base), float(z0)
        self.area_jar = math.pi * self.r_in ** 2
        self.V0 = self.area_jar * (self.z0 - self.base)
        self.a = float(c["tau_y_Pa"]) / (float(c["density"]) * G)
        A = float(c["target_area_m2"])
        self.h_f = float(c["regular_g"]) * 1e-3 / (float(c["density"]) * A)
        self.h_thin = float(c["thin_g"]) * 1e-3 / (float(c["density"]) * A)
        self.reset_state()

    # ---- state
    def reset_state(self) -> None:
        self.V_jar, self.V_face, self.spill, self.picked = self.V0, [0.0, 0.0], 0.0, 0.0
        self.fp = self.D = self.imm = self.anc = self.has = self.film = None
        if hasattr(self, "N"):
            self.fp = np.zeros((2, self.N), bool)
            self.D = np.zeros((2, self.N))
            self.imm = np.zeros((2, self.N), bool)
            self.anc = np.zeros((2, self.N, 2))
            self.has = np.zeros((2, self.N), bool)
            self.film = np.zeros((self.nbx, self.nby))

    def bind(self, model, data) -> None:
        import mujoco
        gid = lambda n: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n))      # noqa: E731
        self.gt, self.gb = gid(self.c["tool_geom"]), gid(self.c["target_geom"])
        self.bj = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.jar))
        self.active = min(self.gt, self.gb, self.bj) >= 0      # a rig that builds the jar alone: the jam stays put
        if not self.active:
            self.reset_state()
            return
        box = int(mujoco.mjtGeom.mjGEOM_BOX)
        if int(model.geom_type[self.gt]) != box or int(model.geom_type[self.gb]) != box:
            raise ValueError("JamFilmHook: the tool and the target must be box geoms")
        hx, hy, hz = (float(v) for v in model.geom_size[self.gt])
        self.S, edge, self.A_s = _face_samples(hx, hy, hz, float(self.c["pitch"]))
        self.N = self.S.shape[1]
        self.lane = math.sqrt(self.A_s)
        self.heap = np.sqrt(2.0 * self.a * np.maximum(edge, 0.0))
        self.R_tool = math.sqrt(hx * hx + hy * hy + hz * hz)
        self.bhx, self.bhy, self.bhz = (float(v) for v in model.geom_size[self.gb])
        area = 4 * self.bhx * self.bhy
        if abs(area / float(self.c["target_area_m2"]) - 1.0) > 0.01:
            raise ValueError(f"JamFilmHook: target top area {area:.6f} m^2 != declared {self.c['target_area_m2']}")
        cell = float(self.c["cell"])
        self.nbx, self.nby = max(1, int(round(2 * self.bhx / cell))), max(1, int(round(2 * self.bhy / cell)))
        self.cx, self.cy = 2 * self.bhx / self.nbx, 2 * self.bhy / self.nby
        self.reset_state()

    def reset(self, model, data) -> None:
        self.reset_state()

    # ---- helpers
    def _hbar(self, f_: int) -> float:
        n = int(self.fp[f_].sum())
        return self.V_face[f_] / (n * self.A_s) if n else 0.0

    def _contact(self, data) -> bool:
        n = int(data.ncon)
        if n == 0:
            return False
        g = np.asarray(data.contact.geom[:n])
        return bool(np.any(((g[:, 0] == self.gt) & (g[:, 1] == self.gb)) | ((g[:, 0] == self.gb) & (g[:, 1] == self.gt))))

    # ---- the law
    def after_step(self, model, data) -> None:
        if not getattr(self, "active", False):
            return
        Rg = np.asarray(data.geom_xmat[self.gt]).reshape(3, 3)
        pg = np.asarray(data.geom_xpos[self.gt])
        Rj = np.asarray(data.xmat[self.bj]).reshape(3, 3)
        pj = np.asarray(data.xpos[self.bj])
        zs = self.base + self.V_jar / self.area_jar
        cj = Rj.T @ (pg - pj)
        if (math.hypot(cj[0], cj[1]) < self.r_in + self.R_tool and cj[2] < zs + self.R_tool) or self.imm.any():
            self._dip(Rg, pg, Rj, pj, zs)
        if self.V_face[0] > 0 or self.V_face[1] > 0:
            self._spill(Rg)
            self._spread(data, Rg, pg)
        else:
            self.has[:] = False

    def _dip(self, Rg, pg, Rj, pj, zs) -> None:
        L = ((pg + self.S.reshape(-1, 3) @ Rg.T) - pj) @ Rj                     # samples in the jar frame
        inside = ((np.hypot(L[:, 0], L[:, 1]) < self.r_in) & (L[:, 2] > self.base) & (L[:, 2] < zs)).reshape(2, -1)
        depth = (zs - L[:, 2]).reshape(2, -1)
        nz = [float((Rj.T @ (s * Rg[:, 2]))[2]) for s in self.SIGN]          # face normals' up component (jar frame)
        for f_ in (0, 1):
            back = inside[f_] & ~self.imm[f_] & self.fp[f_]                  # a loaded sample dips again: its share
            if back.any():                                                   # goes back into the jar
                share = self._hbar(f_) * self.A_s * int(back.sum())
                self.V_face[f_] -= share
                self.V_jar += share
                self.fp[f_][back] = False
                if not self.fp[f_].any():
                    self.V_jar += self.V_face[f_]
                    self.V_face[f_] = 0.0
            col = depth[f_] * max(0.0, nz[f_])
            self.D[f_] = np.where(inside[f_], np.maximum(self.D[f_], col), self.D[f_])
            out = self.imm[f_] & ~inside[f_]                                 # samples leaving the jam this step
            if out.any():
                carried = np.minimum(np.minimum(self.D[f_][out], self.heap[out]), self._h_slide(nz[f_]))
                vol = min(float(carried.sum()) * self.A_s, self.V_jar)
                self.V_face[f_] += vol
                self.V_jar -= vol
                self.picked += vol
                idx = np.flatnonzero(out)
                self.fp[f_][idx[carried > 0]] = True
                self.D[f_][out] = 0.0
        self.imm = inside

    def _h_slide(self, nz: float) -> float:
        s = math.sqrt(max(0.0, 1.0 - nz * nz)) if nz >= 0 else 1.0
        return self.a / s if s > 1e-9 else math.inf

    def _spill(self, Rg) -> None:
        for f_ in (0, 1):
            if self.V_face[f_] <= 0:
                continue
            hb, hmax = self._hbar(f_), self._h_slide(float(self.SIGN[f_] * Rg[2, 2]))
            if hb > hmax:
                ex = (hb - hmax) * int(self.fp[f_].sum()) * self.A_s
                self.V_face[f_] -= ex
                self.spill += ex

    def _spread(self, data, Rg, pg) -> None:
        Rb = np.asarray(data.geom_xmat[self.gb]).reshape(3, 3)
        pb = np.asarray(data.geom_xpos[self.gb])
        cb = Rb.T @ (pg - pb)
        if abs(cb[0]) > self.bhx + self.R_tool or abs(cb[1]) > self.bhy + self.R_tool or abs(cb[2]) > self.R_tool + 0.03:
            self.has[:] = False
            return
        touch = self._contact(data)
        for f_ in (0, 1):
            Lb = ((pg + self.S[f_] @ Rg.T) - pb) @ Rb                          # samples in the bread frame
            hb = self._hbar(f_)
            gap = Lb[:, 2] - self.bhz
            reach = (self.fp[f_] & (np.abs(Lb[:, 0]) < self.bhx) & (np.abs(Lb[:, 1]) < self.bhy) & (gap <= hb)
                     & (gap >= -0.002))
            if self.V_face[f_] <= 0 or float((self.SIGN[f_] * Rg[:, 2]) @ Rb[:, 2]) >= 0:
                reach[:] = False                                             # unloaded, or not facing the bread
            self.has[f_] &= reach                                            # out of reach: the slide anchor is reset
            new = reach & ~self.has[f_]
            self.anc[f_][new] = Lb[new, :2]
            self.has[f_] |= new
            if not touch:                                                    # no blade-bread contact this step: no
                continue                                                     # transfer (the slide keeps accruing)
            d = np.linalg.norm(Lb[:, :2] - self.anc[f_], axis=1)
            ok = reach & ~new & (d >= self.cx)                               # slid at least one raster cell
            if not ok.any():
                continue
            ds = d[ok]
            self.anc[f_][ok] = Lb[ok, :2]
            ix = np.clip(((Lb[ok, 0] + self.bhx) / self.cx).astype(int), 0, self.nbx - 1)
            iy = np.clip(((Lb[ok, 1] + self.bhy) / self.cy).astype(int), 0, self.nby - 1)
            cid = ix * self.nby + iy
            want = np.bincount(cid, weights=self.h_f * self.lane * ds, minlength=self.nbx * self.nby)
            room = np.maximum(self.h_f - self.film.ravel(), 0.0) * self.cx * self.cy
            take = np.minimum(want, room)
            tot = float(take.sum())
            if tot <= 0:
                continue
            if tot > self.V_face[f_]:
                take *= self.V_face[f_] / tot
                tot = self.V_face[f_]
            self.film += (take / (self.cx * self.cy)).reshape(self.nbx, self.nby)
            self.V_face[f_] -= tot
            if self.V_face[f_] <= 1e-15:
                self.V_face[f_] = 0.0
                self.fp[f_][:] = False

    # ---- logs and snapshots
    def extra(self, model, data) -> dict[str, Any]:
        film_v = float(self.film.sum()) * self.cx * self.cy if self.film is not None else 0.0
        load = self.V_face[0] + self.V_face[1]
        n = self.jar
        return {f"{n}_jam_load_ml": load * 1e6, f"{n}_jam_film_ml": film_v * 1e6, f"{n}_jam_spill_ml": self.spill * 1e6,
                f"{n}_jam_jar_ml": self.V_jar * 1e6, f"{n}_jam_picked_ml": self.picked * 1e6,
                f"{n}_jam_level_m": self.base + self.V_jar / self.area_jar,
                f"{n}_jam_cover": float((self.film >= self.h_thin).mean()) if self.film is not None else 0.0,
                f"{n}_jam_balance_ml": (self.V_jar + load + film_v + self.spill - self.V0) * 1e6}

    def get_state(self, model, data) -> dict[str, Any]:
        if self.film is None:
            return {}
        return {"V_jar": self.V_jar, "V_face": list(self.V_face), "spill": self.spill, "picked": self.picked,
                "fp": self.fp.astype(int).tolist(), "D": self.D.tolist(), "imm": self.imm.astype(int).tolist(),
                "anc": self.anc.tolist(), "has": self.has.astype(int).tolist(), "film": self.film.tolist()}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        if not state:
            return
        self.V_jar, self.V_face = float(state["V_jar"]), [float(v) for v in state["V_face"]]
        self.spill, self.picked = float(state["spill"]), float(state["picked"])
        self.fp = np.asarray(state["fp"], bool)
        self.D = np.asarray(state["D"], float)
        self.imm = np.asarray(state["imm"], bool)
        self.anc = np.asarray(state["anc"], float)
        self.has = np.asarray(state["has"], bool)
        self.film = np.asarray(state["film"], float)


@register("k8_jam_film_jar")
def build_jam_film_jar(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """Params: any e6_jam JAR key (geometry; bed_top = the jam surface, default 0.084), lid_seated (default true),
    film: {FILM keys}."""
    params = dict(params or {})
    c = {**FILM, **dict(params.pop("film", None) or {})}
    params.setdefault("bed_top", 0.084)
    g = jar_geometry(params)
    seated = bool(params.get("lid_seated", True))
    p0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat)
    R0 = quat_to_mat(q0)
    lid = f"{name}_lid"
    spec = T.ThreadSpec(name=name, base=name, base_entity=name, parts=[lid], seat_pos=(0.0, 0.0, g["seat_z"]),
                        preset=g["thread_preset"], turns=g["turns"], engaged=lid if seated else None,
                        toggle_geoms=[f"{name}_neck_"], seat_torque=g.get("seat_torque"), running=g.get("running"))
    tp = T.build(spec)
    r_in, r_out = g["r_in"], g["r_out"]
    v_base = math.pi * r_out ** 2 * g["base"]
    v_wall = math.pi * (r_out ** 2 - r_in ** 2) * (g["seat_z"] - g["base"])
    rho_glass = g["glass_mass"] / (v_base + v_wall)
    geoms = []
    for s in jar_glass_geoms(name, g):
        if "_jambed" in s:                           # the jam: visible, no contact (the computed jam pushes nothing)
            if PROP_BITS not in s:
                raise ValueError("k8_jam_film_jar: e6_jam's jam bed bitmask not found")
            s = s.replace(PROP_BITS, 'contype="0" conaffinity="0"').replace("/>", f' density="{f(c["density"])}"/>')
        else:
            s = s.replace("/>", f' density="{f(rho_glass)}"/>')
        geoms.append(s)
    jar_xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  <freejoint name="{name}_free"/>\n  '
               + "\n  ".join(geoms) + "\n  " + tp.follower_xml + "\n</body>")
    lr, lh = g["lid_r"], g["lid_h"]
    lid_pos = p0 + R0 @ np.array([0.0, 0.0, g["seat_z"] if seated else g["top_z"]])
    lid_xml = (f'<body name="{lid}" pos="{fv(lid_pos)}" quat="{fv(q0)}">\n  <freejoint name="{lid}_free"/>\n  '
               f'<geom name="{lid}_disc" type="cylinder" size="{f(lr)} {f(lh / 2)}" pos="0 0 {f(lh / 2)}" '
               f'mass="{f(g["lid_mass"])}" {GLASS} rgba="{LID_RGBA}"/>\n</body>')
    lp, irep = T.floor_part_inertia(ObjectParts(name=lid, worldbody=lid_xml), lid)
    hook = JamFilmHook(name, c, r_in, g["base"], g["bed_top"])
    info = dict(tp.info)
    aabb = [[-g["neck_out"], -g["neck_out"], 0.0], [g["neck_out"], g["neck_out"], g["top_z"]]]
    film_c = {"law": "k8_paste.JamFilmHook", "tool_geom": c["tool_geom"], "target_geom": c["target_geom"],
              "tau_y_Pa": c["tau_y_Pa"], "density": c["density"], "a_m": round(hook.a, 6),
              "film_m": round(hook.h_f, 7), "thin_m": round(hook.h_thin, 7), "regular_g": c["regular_g"],
              "thin_g": c["thin_g"], "target_area_m2": c["target_area_m2"], "pitch": c["pitch"], "cell": c["cell"],
              "jar_ml": round(hook.V0 * 1e6, 3), "surface_z_local": g["bed_top"],
              "extras": [f"{name}_jam_{k}" for k in ("load_ml", "film_ml", "spill_ml", "jar_ml", "picked_ml",
                                                      "level_m", "cover", "balance_ml")],
              "refs": FILM_REFS}
    constants = {
        name: {"kind": "jam_jar", "builder": "k8_jam_film_jar", "entity": name, "radius": r_out,
               "height": g["seat_z"], "aabb": aabb, "lid": lid, "parts": [lid], "mouth_radius": r_in,
               "rim_z": g["top_z"], "seat_z": g["seat_z"], "bed_top_z": g["bed_top"], "glass_mass": g["glass_mass"],
               "thread": info, "jam_film": film_c, "up_axis": [0.0, 0.0, 1.0]},
        lid: {"kind": "jar_lid", "entity": lid, "radius": lr, "height": lh, "mass": g["lid_mass"],
              "aabb": [[-lr, -lr, 0.0], [lr, lr, lh]], "thread": info, "inertia_floor": irep},
    }
    return ObjectParts(
        name=name, worldbody=jar_xml + "\n" + lp.worldbody, equality=tp.equality_xml,
        entities={name: [name, f"{name}_follower"], lid: [lid]}, object_frames={name: name, lid: lid},
        constants=constants, hooks=list(tp.hooks) + [hook], init_qpos=dict(tp.init_qpos))


# ======================================================================================================================
# ADL-034 yogurt_spoon: the COMPUTED SPOONFUL (2026-11-21, same six conditions).
#
#     - {name: cup, type: k8_yogurt_cup, on_table: [x, y], params: {yogurt: {spoon: spoon}}}
#     - {name: spoon, type: e6_concave_spoon, ...}            (the declared tool: the concave dish of the dinner spoon)
#
# `k8_yogurt_cup` = e6_yogurt_cup's PP cup and 6-strip foil lid on its adhesive seal (e6_yogurt.py pieces, reused unchanged:
# cup_geoms, lid_design, lid_xml, LidLog, the root patch pairs) with the 150 g of yogurt as a computed volume instead of
# particles (8 mm frictional spheres jam at 12-20 N against a real ~0.1 N, so no spoonful could be shown).
#
# What the yogurt is (SpoonfulHook): a volume bookkeeping with three stores, conserved to round-off at every step
# (cup + in the spoon's bowl + spilled = the 150 g's volume):
#   * IN THE CUP: a level fill of the cup's tapered inner wall from the base to the surface z_s(V_cup) (cup frame; the
#     surface stays level in the cup frame, a yield-stress paste does not run: see the limits). Its visible geoms
#     (`<name>_yogN`, the initial fill) have NO contact (contype 0 / conaffinity 0) and carry the yogurt's mass.
#   * IN THE BOWL (the tool = the spoon's concave dish, e6_concave_spoon, verified against the compiled geoms at bind):
#     the dish opening (the rim's inner ellipse) is sampled on a `pitch` grid; sample i owns the cavity column under it
#     along the bowl's normal (the spoon's +z), depth c_i (floor -> rim, the dish's linear wall between the floor and rim
#     ellipses), plus a heap column above the rim of at most H_i = sqrt(2 a e_i) (e_i = the sample's distance to the
#     rim; the perfectly plastic heap profile). A sample is IMMERSED while its floor point lies inside the cup's inner
#     wall and below z_s. While immersed it records the yogurt column along the normal from its floor point up to the
#     surface, D_i = max over the immersion of (z_s - z_floor) / n_z (n_z = the bowl normal's cup-frame up component;
#     n_z <= 0.05, a bowl on its side or face down, records 0), capped at c_i + H_i. When the sample leaves the yogurt it
#     keeps q_i = D_i, and that volume (q_i x the sample area) moves from the cup to the bowl. A loaded sample that dips
#     again returns its load to the cup first.
#   * SPILL (the loss law, every step the bowl turns or a rim point leaves the yogurt): a yield-stress paste's free
#     surface can stand at most sqrt(2 a d) above a point of the rim it could run over (a rim point in the AIR: one
#     still in the cup's yogurt is no way out), d = the horizontal distance (the plastic heap envelope,
#     Nye 1951 / Coussot et al. 1996; a -> 0 gives a liquid's "level below the lowest rim point"). Each loaded column's
#     top (world) is cut to min over the rim points b of (z_b + sqrt(2 a d_ib)); the excess is spill (counted, not
#     placed). A level bowl keeps its full heap; a tilted one loses first at its low side; a bowl turned past n_z 0.05
#     (world) loses everything. Spill while the dish is over the open cup (its rim centre inside the mouth, < 3 cm above the
#     rim) runs back into the cup (counted as returned_ml); elsewhere it is lost (spill_ml).
# It applies NO force and writes NOTHING in MuJoCo's model or data (read-only: body poses); time and scripts cannot
# fire it: every transfer needs the dish's pose in the yogurt. Only the declared dish carries yogurt (a finger, the
# handle, the spoon's back never does).
#
# Logged (extra/<cup>_yog_*): load_ml, load_g (in the bowl), spill_ml, cup_ml, picked_ml (cumulative lifted from the
# cup), returned_ml (cumulative run back into the cup), level_m (z_s, cup frame), immersed (samples in the yogurt), balance_ml (conservation error, ~0).
#
# Numbers ([V] seen at the source, [S] standard result, [D] derived, [E] estimate, [C] chosen):
# * tau_y 34.2 Pa [V, abstract: Yoon W.B. 2009, Food Eng. Prog. 13(1):70-73, stirred yogurt, vane, 34.2 Pa at 12 C
#   (11.9 Pa at 38 C); already e6_yogurt's cohesion source]; density 1.04 g/mL [S: yogurt 1.03-1.05 g/mL, e6_yogurt];
#   a = tau_y / (rho g) = 3.35 mm [D]. 150 g [E: the planned cup] = 144.2 mL -> the surface 51.4 mm above the cup's base,
#   13.6 mm under the rim [D: the builder's tapered wall].
# * heap profile h = sqrt(2 a x) [S: Nye 1951; Coussot, Proust & Ancey 1996, J. Non-Newtonian Fluid Mech. 66:55-70]
#   (as JamFilmHook); used both as the heap cap and as the spill envelope.
# * the dish: e6_concave_spoon's (catalog dinner_spoon bowl 62 x 40 mm; floor ellipse 0.62 x the bowl, rim = the bowl
#   less the 1.2 mm wall, inner depth 8 mm [E: dinner-spoon bowls 6-10 mm]) -> the level cavity 9.7 mL [D];
#   pitch 1 mm, 64 rim points [C: numerical].
# Limits: the yogurt exerts no force (a spoon moving through real
# 34 Pa yogurt meets ~0.1 N) and its mass stays in the cup (the spoonful's 0.07 N is not added to the spoon); the cup's
# surface stays level in the cup frame and a dip's hole refills at once (a cup tilted past ~18 deg would slump in
# reality: the heap allows a 22 mm rise across the 71 mm mouth); spilled yogurt is counted, not placed; yogurt moves
# only cup -> bowl (wiping the bowl on the rim keeps the load); the bowl's columns do not exchange material (the spill
# only removes, never re-distributes).
# ======================================================================================================================
YOGURT = {"spoon": "spoon", "catalog": "dinner_spoon", "tau_y_Pa": 34.2, "density": 1040.0, "mass_g": 150.0,
          "pitch": 0.001, "n_rim": 64, "nz_min": 0.05}
YOG_REFS = [
    "tau_y 34.2 Pa: Yoon W.B. 2009, Food Eng. Prog. 13(1):70-73 (stirred yogurt, vane, 12 C) [V, abstract]",
    "density 1.04 g/mL: yogurt 1.03-1.05 g/mL (e6_yogurt.py) [S]",
    "heap profile / spill envelope h = sqrt(2 tau_y d / (rho g)): Nye 1951; Coussot, Proust & Ancey 1996, J. Non-Newt. "
    "Fluid Mech. 66:55-70 [S]",
    "dish: e6_concave_spoon on the catalog dinner_spoon bowl (inner depth 8 mm [E: dinner-spoon bowls 6-10 mm]) [D]",
]


def dish_geometry(catalog: str = "dinner_spoon", dish: dict | None = None) -> dict:
    """The concave dish e6_concave_spoon builds (spoon body frame): floor and rim ellipses, centre, z of floor / rim."""
    from hoigenbench.grasp.api import catalog_object
    from .e6_yogurt import SPOON_DISH
    dp = {**SPOON_DISH, **(dish or {})}
    bl = next(p for p in catalog_object(catalog)["parts"] if p["name"] == "bowl")
    (bx, _by, bz), (ax, ay, az) = bl["pos"], bl["size"]
    fs = float(dp["floor_scale"])
    return {"cx": float(bx), "floor_ax": (ax * fs, ay * fs), "rim_ax": (ax - dp["wall_t"], ay - dp["wall_t"]),
            "z_floor": bz - az + dp["floor_t"], "z_rim": bz - az + dp["rim_z"],
            "floor_geom_size": (ax * fs, ay * fs, dp["floor_t"] / 2), "floor_geom_pos": (bx, 0.0, bz - az + dp["floor_t"] / 2)}


def dish_samples(dg: dict, pitch: float, n_rim: int, a: float):
    """Samples of the rim opening (x, y relative to the dish centre), their cavity depths c, heap caps H, area, rim pts."""
    (Ar, Br), (Af, Bf) = dg["rim_ax"], dg["floor_ax"]
    xs = np.arange(-Ar + pitch / 2, Ar, pitch)
    ys = np.arange(-Br + pitch / 2, Br, pitch)
    X, Y = (v.ravel() for v in np.meshgrid(xs, ys, indexing="ij"))
    keep = (X / Ar) ** 2 + (Y / Br) ** 2 < 1.0
    X, Y = X[keep], Y[keep]
    lo, hi = np.zeros_like(X), np.ones_like(X)
    for _ in range(40):                              # s: the sample lies on the ellipse interpolated floor -> rim
        s = 0.5 * (lo + hi)
        inside = (X / (Af + s * (Ar - Af))) ** 2 + (Y / (Bf + s * (Br - Bf))) ** 2 <= 1.0
        hi, lo = np.where(inside, s, hi), np.where(inside, lo, s)
    s = np.where((X / Af) ** 2 + (Y / Bf) ** 2 <= 1.0, 0.0, hi)
    depth = dg["z_rim"] - dg["z_floor"]
    c = depth * (1.0 - s)
    th = 2 * np.pi * (np.arange(n_rim) + 0.5) / n_rim
    B = np.stack([Ar * np.cos(th), Br * np.sin(th)], 1)
    e = np.min(np.hypot(X[:, None] - B[None, :, 0], Y[:, None] - B[None, :, 1]), axis=1)
    H = np.sqrt(2.0 * a * e)
    return X, Y, c, H, pitch * pitch, B


class SpoonfulHook(Hook):
    """The computed yogurt: cup volume -> the spoon's dish (immersion, lift-out), spill by the plastic
    heap envelope. Read-only on MuJoCo's state; no force."""

    def __init__(self, cup: str, c: dict, g: dict, z0: float):
        self.cup, self.c, self.g = cup, dict(c), g
        self.a = float(c["tau_y_Pa"]) / (float(c["density"]) * G)
        self.rho = float(c["density"])
        self.dg = dish_geometry(c["catalog"], c.get("dish"))
        X, Y, self.cav, self.H, self.A_s, B = dish_samples(self.dg, float(c["pitch"]), int(c["n_rim"]), self.a)
        self.N = X.size
        self.cap = self.cav + self.H
        self.F_loc = np.stack([X + self.dg["cx"], Y, np.full_like(X, self.dg["z_rim"]) - self.cav], 1)  # floor points
        self.B_loc = np.stack([B[:, 0] + self.dg["cx"], B[:, 1], np.full(len(B), self.dg["z_rim"])], 1)
        self.bc_loc = np.array([self.dg["cx"], 0.0, self.dg["z_rim"]])
        self.R_bowl = float(self.dg["rim_ax"][0]) + 0.01
        zs = np.linspace(g["base"], g["wall_top"], 4001)
        rr = g["r_base_in"] + (g["r_top_in"] - g["r_base_in"]) * (zs - g["base"]) / (g["wall_top"] - g["base"])
        self.zs_tab = zs
        self.V_tab = np.concatenate([[0.0], np.cumsum(np.pi * 0.5 * (rr[1:] ** 2 + rr[:-1] ** 2) * np.diff(zs))])
        self.V0 = float(c["mass_g"]) * 1e-3 / self.rho
        self.z0 = float(z0)
        self.V_cav = float(self.cav.sum()) * self.A_s
        self.reset_state()

    def level(self, V: float) -> float:
        return float(np.interp(V, self.V_tab, self.zs_tab))

    def reset_state(self) -> None:
        self.V_cup, self.spill, self.picked, self.returned = self.V0, 0.0, 0.0, 0.0
        self.q, self.D = np.zeros(self.N), np.zeros(self.N)
        self.imm = np.zeros(self.N, bool)
        self.R_last, self.wet_last = None, None
        self.new_load = False

    def bind(self, model, data) -> None:
        import mujoco
        self.bc = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.cup))
        sp = str(self.c["spoon"])
        self.bs = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sp))
        self.active = min(self.bc, self.bs) >= 0           # a rig that builds the cup alone: the yogurt stays put
        if self.active:
            gf = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{sp}_bowl"))
            ok = (gf >= 0 and int(model.geom_bodyid[gf]) == self.bs
                  and np.allclose(model.geom_size[gf], self.dg["floor_geom_size"], atol=2e-6)
                  and np.allclose(model.geom_pos[gf], self.dg["floor_geom_pos"], atol=2e-6))
            if not ok:
                raise ValueError(f"SpoonfulHook: {sp}_bowl is not the declared e6_concave_spoon dish floor")
        self.reset_state()

    def reset(self, model, data) -> None:
        self.reset_state()

    def after_step(self, model, data) -> None:
        if not getattr(self, "active", False):
            return
        Rs = np.asarray(data.xmat[self.bs]).reshape(3, 3)
        ps = np.asarray(data.xpos[self.bs])
        Rc = np.asarray(data.xmat[self.bc]).reshape(3, 3)
        pc = np.asarray(data.xpos[self.bc])
        zs = self.level(self.V_cup)
        cl = Rc.T @ (ps + Rs @ self.bc_loc - pc)
        loaded_before = bool((self.q > 0).any())
        self.new_load = False
        if (math.hypot(cl[0], cl[1]) < self.g["flange_out"] + self.R_bowl and cl[2] < zs + self.R_bowl) or self.imm.any():
            self._dip(Rs, ps, Rc, pc, zs)
        if (self.q > 0).any():
            Lb = (ps + self.B_loc @ Rs.T - pc) @ Rc                         # rim points in the cup frame
            wet = (np.hypot(Lb[:, 0], Lb[:, 1]) < self._r_in(Lb[:, 2])) & (Lb[:, 2] > self.g["base"]) & (Lb[:, 2] < zs)
            if (self.R_last is None or not loaded_before or self.new_load or self.wet_last is None
                    or not np.array_equal(wet, self.wet_last) or float(np.abs(Rs - self.R_last).max()) > 1e-7):
                s0 = self.spill
                self._spill(Rs, ps, ~wet)
                self.R_last, self.wet_last = Rs.copy(), wet
                if self.spill > s0 and math.hypot(cl[0], cl[1]) < self.g["r_top_in"] and cl[2] < self.g["height"] + 0.03:
                    self.V_cup += self.spill - s0                           # it runs off over the open cup: back in
                    self.returned += self.spill - s0
                    self.spill = s0

    def _dip(self, Rs, ps, Rc, pc, zs) -> None:
        L = (ps + self.F_loc @ Rs.T - pc) @ Rc                              # floor points in the cup frame
        inside = (np.hypot(L[:, 0], L[:, 1]) < self._r_in(L[:, 2])) & (L[:, 2] > self.g["base"]) & (L[:, 2] < zs)
        nz = float(Rs[:, 2] @ Rc[:, 2])
        back = inside & ~self.imm & (self.q > 0)                            # a loaded sample dips again
        if back.any():
            self.V_cup += float(self.q[back].sum()) * self.A_s
            self.q[back] = 0.0
        col = np.clip((zs - L[:, 2]) / nz, 0.0, self.cap) if nz > float(self.c["nz_min"]) else np.zeros(self.N)
        self.D = np.where(inside, np.maximum(self.D, col), self.D)
        out = self.imm & ~inside                                            # samples leaving the yogurt this step
        self.new_load = False
        if out.any():
            want = float(self.D[out].sum()) * self.A_s
            k = min(1.0, self.V_cup / want) if want > 0 else 0.0
            self.q[out] = self.D[out] * k
            self.V_cup -= want * k
            self.picked += want * k
            self.D[out] = 0.0
            self.new_load = want > 0
        self.imm = inside

    def _r_in(self, z):
        g = self.g
        return g["r_base_in"] + (g["r_top_in"] - g["r_base_in"]) * np.clip((z - g["base"]) / (g["wall_top"] - g["base"]), 0, 1)

    def _spill(self, Rs, ps, dry=None) -> None:
        """Cut each loaded column's top to the plastic envelope over the rim points in the air (`dry`: a rim point still
        in the cup's yogurt is no way out): the largest q <= q_i whose top lies under the envelope (bisection: the top
        of a tilted column moves sideways as it shrinks). A bowl past nz_min loses everything."""
        nzw = float(Rs[2, 2])
        idx = np.flatnonzero(self.q > 0)
        if idx.size == 0:
            return
        if nzw <= float(self.c["nz_min"]):
            ex = self.q[idx].copy()
        else:
            B = ps + self.B_loc @ Rs.T
            if dry is not None:
                B = B[dry]
            if len(B) == 0:
                return
            ez = Rs[:, 2]
            F = ps + self.F_loc[idx] @ Rs.T

            def over(qv, rows):
                T = F[rows] + qv[:, None] * ez
                dh = np.hypot(T[:, None, 0] - B[None, :, 0], T[:, None, 1] - B[None, :, 1])
                return T[:, 2] - np.min(B[None, :, 2] + np.sqrt(2.0 * self.a * dh), axis=1)

            q0 = self.q[idx]
            bad = over(q0, np.arange(idx.size)) > 1e-9
            if not bad.any():
                return
            rows = np.flatnonzero(bad)
            lo, hi = np.zeros(rows.size), q0[rows].copy()
            for _ in range(24):                                              # 24 halvings: < 1e-9 m of a 20 mm column
                mid = 0.5 * (lo + hi)
                ok = over(mid, rows) <= 0.0
                lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
            ex = np.zeros(idx.size)
            ex[rows] = q0[rows] - lo
        if ex.any():
            self.q[idx] -= ex
            self.q[self.q < 1e-12] = 0.0
            self.spill += float(ex.sum()) * self.A_s

    def extra(self, model, data) -> dict[str, Any]:
        load = float(self.q.sum()) * self.A_s
        n = self.cup
        return {f"{n}_yog_load_ml": load * 1e6, f"{n}_yog_load_g": load * self.rho * 1e3,
                f"{n}_yog_spill_ml": self.spill * 1e6, f"{n}_yog_cup_ml": self.V_cup * 1e6,
                f"{n}_yog_picked_ml": self.picked * 1e6, f"{n}_yog_returned_ml": self.returned * 1e6,
                f"{n}_yog_level_m": self.level(self.V_cup),
                f"{n}_yog_immersed": float(self.imm.sum()),
                f"{n}_yog_balance_ml": (self.V_cup + load + self.spill - self.V0) * 1e6}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"V_cup": self.V_cup, "spill": self.spill, "picked": self.picked, "returned": self.returned,
                "q": self.q.tolist(),
                "D": self.D.tolist(), "imm": self.imm.astype(int).tolist(),
                "R_last": None if self.R_last is None else self.R_last.tolist()}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        if not state:
            return
        self.V_cup, self.spill, self.picked = float(state["V_cup"]), float(state["spill"]), float(state["picked"])
        self.returned = float(state.get("returned", 0.0))
        self.q, self.D = np.asarray(state["q"], float), np.asarray(state["D"], float)
        self.imm = np.asarray(state["imm"], bool)
        self.R_last = None if state.get("R_last") is None else np.asarray(state["R_last"], float)


def _pack_geoms(name: str, g: dict, lp: dict, offs, m_each: float) -> list[str]:
    """Opt-in multipack: per neighbour a sealed full cup as 3 stacked PP cylinders (the tapered body), the flange
    disc and its foil (one cylinder to the lid's top); PROP bits (never the flange's seal bit 64); mass m_each by volume."""
    from . import e6_yogurt as E
    rb, rt, wt, h = g["r_base_in"] + g["wall"], g["r_top_in"] + g["wall"], g["wall_top"], g["height"]
    zs = [0.0, wt / 3, 2 * wt / 3, wt]
    segs = [(rb + (rt - rb) * (zs[i] + zs[i + 1]) / (2 * wt), zs[i], zs[i + 1]) for i in range(3)]
    segs.append((g["flange_out"], wt, h + lp["t"]))
    vol = [math.pi * r * r * (b - a) for r, a, b in segs]
    out = []
    for j, (dx, dy) in enumerate(offs):
        for i, ((r, a, b), v) in enumerate(zip(segs, vol)):
            out.append(f'<geom name="{name}_pk{j}_{i}" type="cylinder" size="{f(r)} {f((b - a) / 2)}" '
                       f'pos="{f(dx)} {f(dy)} {f((a + b) / 2)}" mass="{f(m_each * v / sum(vol))}" {E.PP} {E.PROP_BITS} '
                       f'rgba="{E.PP_RGBA}"/>')
    return out


@register("k8_yogurt_cup")
def build_k8_yogurt_cup(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """Params: any e6_yogurt CUP / LID key; lid (object name, default "lid"); yogurt: {YOGURT keys}."""
    from . import e6_yogurt as E
    params = dict(params or {})
    c = {**YOGURT, **dict(params.pop("yogurt", None) or {})}
    g = E.cup_geometry(params)
    lp = {**E.LID, **{k: params[k] for k in E.LID if k in params}}
    lid = str(params.get("lid", "lid"))
    p0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat)
    geoms = E.cup_geoms(name, g)
    rb = g["r_base_in"] + g["wall"]
    v_base = math.pi * rb ** 2 * g["base"]
    v_wall = 2 * math.pi * 0.5 * (g["r_base_in"] + g["r_top_in"]) * g["wall"] * (g["wall_top"] - g["base"])
    v_fl = math.pi * (g["flange_out"] ** 2 - g["r_top_in"] ** 2) * g["flange_t"]
    rho_pp = g["cup_mass"] / (v_base + v_wall + v_fl)
    geoms = [s.replace("/>", f' density="{f(rho_pp)}"/>') for s in geoms]
    hook = SpoonfulHook(name, c, g, 0.0)
    z_s = hook.level(hook.V0)
    hook.z0 = z_s
    m_y = float(c["mass_g"]) * 1e-3
    lay = E.bed_layers(g, {"bed_z": z_s, "bed_n": 6})
    vol = [math.pi * r * r * (b - a) for r, a, b in lay]
    geoms += [f'<geom name="{name}_yog{i}" type="cylinder" size="{f(r)} {f((b - a) / 2)}" pos="0 0 {f((a + b) / 2)}" '
              f'mass="{f(m_y * v / sum(vol))}" contype="0" conaffinity="0" group="1" rgba="{E.YOG_RGBA}"/>'
              for i, ((r, a, b), v) in enumerate(zip(lay, vol))]
    D = E.lid_design(g, lp)
    lxml, act, ctrl, specs = E.lid_xml(name, lid, g, lp, D)
    # OPT-IN (2026-12-03): `pack: 4` = the cup is one corner of a sealed 2 x 2 multipack joined at the flanges
    # (neighbours at cup-frame (-s, 0), (0, -s), (-s, -s), s = 2 x flange_out: the hinge side and the far side, never the
    # tab side); `pack: 2` = a twin pack (neighbour at (0, -s)). The neighbours are sealed full cups (solid PP-cup stand-ins,
    # each the cup's full mass) in the cup's own body. 0 / absent (default) = a single cup, XML unchanged.
    npk = int(params.get("pack", 0) or 0)
    s_pk = 2.0 * g["flange_out"]
    pk_off = {0: [], 2: [(0.0, -s_pk)], 4: [(-s_pk, 0.0), (0.0, -s_pk), (-s_pk, -s_pk)]}[npk]
    # OPT-IN (2026-12-03): `pack_y: 1` mirrors the neighbours to the cup frame's +y side ((-s, 0), (0, s), (-s, s)):
    # still the hinge side and never the tab side. Absent / -1 (default) = the layout above, XML unchanged.
    if float(params.get("pack_y", -1) or -1) > 0:
        pk_off = [(dx, -dy) for dx, dy in pk_off]
    m_each = g["cup_mass"] + float(c["mass_g"]) * 1e-3 + lp["mass"]
    if pk_off:
        geoms += _pack_geoms(name, g, lp, pk_off, m_each)
    cup_xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  <freejoint name="{name}_free"/>\n  '
               + "\n  ".join(geoms) + "\n  " + lxml + "\n</body>")
    R = g["flange_out"]
    lid_bodies = [lid] + [f"{lid}_s{k}" for k in range(1, int(lp["n_strips"]))] + \
                 [f"{lid}_p{k}" for k in range(int(lp["n_strips"]))] + ([f"{lid}_t"] if int(lp.get("tab_hinge", 0) or 0) > 0 else [])
    aabb = [[-R, -R, 0.0], [R + lp["tab_len"], R, g["height"] + lp["t"]]]
    if int(lp.get("tab_hinge", 0) or 0) > 0:          # opt-in: a tab bent up reaches higher than the foil
        aabb[1][2] = max(aabb[1][2], g["height"] + lp["t"] + lp["tab_len"] * math.sin(math.radians(float(lp.get("tab_up_deg", 0.0) or 0.0))))
    if pk_off:
        aabb[0][0] = min(aabb[0][0], min(o[0] for o in pk_off) - R)
        aabb[0][1] = min(aabb[0][1], min(o[1] for o in pk_off) - R)
        aabb[1][1] = max(aabb[1][1], max(o[1] for o in pk_off) + R)
    yc = {"law": "k8_paste.SpoonfulHook", "tool": f'{c["spoon"]} (e6_concave_spoon dish, catalog {c["catalog"]})',
          "tau_y_Pa": c["tau_y_Pa"], "density": c["density"], "mass_g": c["mass_g"], "a_m": round(hook.a, 6),
          "volume_ml": round(hook.V0 * 1e6, 3), "surface_z_local": round(z_s, 6),
          "dish_cavity_ml": round(hook.V_cav * 1e6, 3), "dish": {k: (list(v) if isinstance(v, tuple) else v)
                                                                 for k, v in hook.dg.items()},
          "pitch": c["pitch"], "n_rim": c["n_rim"], "nz_min": c["nz_min"], "n_samples": int(hook.N),
          "extras": [f"{name}_yog_{k}" for k in ("load_ml", "load_g", "spill_ml", "cup_ml", "picked_ml", "returned_ml", "level_m",
                                                 "immersed", "balance_ml")], "refs": YOG_REFS}
    constants = {
        name: {"kind": "yogurt_cup", "builder": "k8_yogurt_cup", "entity": name, "radius": g["r_top_in"] + g["wall"],
               "height": g["height"], "dims": {"height": g["height"], "top_diameter": 2 * (g["r_top_in"] + g["wall"]),
               "base_diameter": 2 * rb, "flange_out": R}, "aabb": aabb, "mouth_radius": g["r_top_in"],
               "rim_z": g["height"], "mass": g["cup_mass"] + m_y + lp["mass"] + m_each * len(pk_off), "yogurt": yc,
               "adhesion": specs, "lid": lid, "up_axis": [0.0, 0.0, 1.0]},
        lid: {"kind": "foil_lid", "entity": lid, "n_strips": int(lp["n_strips"]), "strip_w": D["w"],
              "radius": R, "tab": {"len": lp["tab_len"], "w": lp["tab_w"]}, "mass": lp["mass"],
              "frame": "the tab strip's crease line (far edge) centre, x toward the tab, z normal to the foil",
              "strips": [{k_: (round(v, 6) if isinstance(v, float) else v) for k_, v in s.items()}
                         for s in D["strips"]], "root_hinge": f"{lid}_s{int(lp['n_strips']) - 1}_crease",
              "aabb": [[0.0, -R, -lp["t"] / 2], [D["w"] + lp["tab_len"], R, lp["t"] / 2]]},
    }
    if pk_off:
        constants[name]["pack"] = {"n": npk, "offsets_local": [list(o) for o in pk_off], "mass_each": round(m_each, 6),
                                   "note": "opt-in: sealed neighbour cups joined at the flanges, in the cup body"}
    # the root strip's patch meets the flange only through explicit pairs (as e6_yogurt_cup, unchanged)
    nseg, kr = int(g["n_seg"]), int(lp["n_strips"]) - 1
    sr = D["strips"][kr]
    pairs = []
    light = E.LIGHT.replace(' priority="2"', "")
    for sd, sg in (("a", 1), ("b", -1)):
        th = math.atan2(sg * sr["cy"], sr["cx"]) % (2 * math.pi)
        i0 = int(round(th / (2 * math.pi / nseg)))
        for i in (i0 - 1, i0, i0 + 1):
            pairs.append(f'<pair geom1="{lid}_p{kr}_{sd}" geom2="{name}_flange_{i % nseg:02d}" condim="1" '
                         f'margin="{f(lp["margin"])}" gap="{f(lp["gap"])}" {light}/>')
    parts = ObjectParts(
        name=name, worldbody=cup_xml, contact="".join(pairs), entities={name: [name], lid: lid_bodies},
        object_frames={name: name, lid: lid}, constants=constants,
        hooks=[E.LidLog(name, lid, int(lp["n_strips"]), D["w"] / 2), hook]
        + ([E.SealRelease(lid, int(lp["n_strips"]))] if int(lp.get("seal_release", 0) or 0) > 0 else []))   # opt-in seal release
    parts.actuator = act
    parts.actuator_ctrl = ctrl
    return parts
