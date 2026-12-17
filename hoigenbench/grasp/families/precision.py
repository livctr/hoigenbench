"""Precision-grasp family: tip pinch (Feix 24), palmar pinch (9), tripod (14), quadpod (27) of small
objects and thin rods picked off their support (a table): caps, pills, batteries, keys, coins, earbuds, small blocks,
pens, pencils, toothbrushes, utensils. Lateral pinch (16) is listed in GRASP_TYPES for the selector but has no planner
here yet (applicable() never proposes it).

Everything is sized from the object's geometry at its live pose (catalog parts -> surface points -> the pinch site),
from the hand model (fingertip clearance over the support at the contact pose) and from published human data; nothing
is a per-object constant. The pipeline:

1. `object_points(obj)`: the catalog parts (O's schema: z up, origin at the centre of the bottom face; primitives box /
   cylinder / capsule / sphere / ellipsoid with MuJoCo half-sizes, pos, quat) sampled on their surfaces, in the object
   frame.
2. `plan_site(...)` (at run time, from obs): the points placed at the object's pose; for every candidate pinch line
   (horizontal directions every 10 deg, through the centre of mass, through the graspable parts' footprint centroid
   when the COM is off them, and, for long objects, every 10 mm along the long axis) the object's width across a
   pad-wide band, its height there and the side the thumb would take; a line must pass through the object at its
   centre and be antipodal (at most 6 % + 1 mm wider than the narrowest line there). The site is the narrowest band
   nearest the centre of mass with the thumb toward the shoulder (people pick small objects with the thumb on the near
   side); long objects are taken across their long axis (the narrowest width, the least torque).
3. `choose_type(...)`: the Feix type from the band's width and height and the object's elongation (thresholds labelled
   CHOSEN, after the size findings of Feix, Bullock & Dollar 2014 [unverified page] and Cutkosky 1989).
4. The contact height (`contact_height`, `stable_heights`): only where both walls across the pinch line are within 30
   deg of vertical (on a lying cylinder or an egg: about the equator), the lowest there at which every finger collider
   of the closed shape clears the support by `table_clear` (hand model at the contact pose), below the object's top.
   Objects too low for the pad shapes get the tip-contact shape (`tip_shape`: each fingertip END placed on the wall by
   a per-digit IK, distal phalanx steep).
5. Execution with the shared pinch skill (skills/pinch.py TripodPinch with this family's opt-in arguments): reach to a
   pre-grasp pose above the site (high enough for the open fingers to clear a tall object's top), a vertical descent
   with the opening sized so the fingertips come down beside the object (arrival measured; a fingertip touching the
   support stops it), a contact-gated closure (each digit stops at its first touch and trims toward ~1 N), a check of
   opposition about the site, the arm command moved to the measured hand ("unpress"), then a per-digit force loop
   (PinchHold / PinchGrip, depth floor at each digit's own closing depth) that keeps the grip until the release.

v0.7 (a dev module promoted unchanged): objects at
most LOW_TOP_MAX (15 mm) tall (pens, pencils, straws, batteries, toothbrushes, utensils, pills, keys) take the SWEEP
PINCH (section "v0.7: low objects" below): the open fingertips are set down on the table beside the object and slid
together along it, then the object is lifted inside the pinch (LiftOff, the regrasp hook) and carried, placed and
released by the family's own transport / place / release hooks. Taller objects run v0.5 (grasp_steps_v05) unchanged.

Planners use only info / obs (the policy rule).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

FAMILY = "precision"
GRASP_TYPES = [24, 9, 14, 27, 16]
TYPE_NAMES = {24: "tip pinch", 9: "palmar pinch", 14: "tripod", 27: "quadpod", 16: "lateral pinch"}

# ---- chosen thresholds (CHOSEN unless a source is given) ------------------------------------------------------------
LARGEST_MAX = 0.065          # m: compact objects up to ~6 cm (scope; Feix 2014: precision grasps dominate for objects
                             # with grasped dimension < ~5 cm and mass < ~0.25 kg [unverified numbers])
ROD_WIDTH_MAX = 0.025        # m: a "thin rod" is at most 2.5 cm across ...
ROD_ASPECT_MIN = 2.5         # ... and at least 2.5 x as long as it is wide
TIP_WIDTH_MAX = 0.012        # m: below this width (pills, coins, keys flat) the tip pinch
TRIPOD_WIDTH = (0.012, 0.045)    # m: compact objects of this width: tripod; wider (to LARGEST_MAX): quadpod
PAD_BAND = 0.004             # m: half-width of the band a fingertip pad covers along the object (pad ~8 mm wide)
H_PAD = 0.011                # m: object height above the support at a site from which the pad shapes keep their
                             # fingertips out of the support (the cap's tripod clears it by -0.3 mm at a 10.4 mm pad
                             # height); lower sites need the tip-contact shape (CHOSEN from the hand model's numbers)
ANTIPODAL_TOL = 1.06         # a pinch line at most 6 % (+1 mm) wider than the narrowest through its centre (CHOSEN)
PAD_MIN_CLEAR = -0.002       # m: the pad shapes are used down to this collider clearance (the descent stops when a
                             # fingertip touches the support); lower than that the tip-contact shape (CHOSEN)
TABLE_CLEAR = -0.001         # m: every finger collider at least this far above the support at the contact pose (the
                             # arm sits 1-4 mm off its command under load: earlier pinch logs; first rig run, 2 mm: the
                             # thumb's distal link pressed the table at 3.5 N)
TOP_MARGIN = 0.0025          # m: the pad contact this far below the object's top
WALL_TILT_MAX_DEG = 30.0     # deg: a pad contact only where both walls across the pinch line are within this of vertical
                             # (their normals within 30 deg of the pinch line, inside the friction cone atan(0.8) = 39 deg
                             # with margin): on a lying cylinder or an egg a pinch above the equator squeezes the object
                             # down and out of the pads once it is off the table (CHOSEN; the antipodal / friction-cone
                             # condition: Nguyen 1988 Int J Robot Res 7(3):3-16, doi 10.1177/027836498800700301, verified)
PRE_UP = 0.035               # m: the pre-grasp pose this far back along the approach (above the site)
F_HOLD_N = 1.5               # N per digit while held and moved (CHOSEN): a 1 N floor with a compliant hand (0.5) lost a
                             # 3 g cap 0.4 s into a 15 cm carry (first rig runs). NOT human-like for very light objects:
                             # people hold a 6 g object with ~0.13-0.18 N and a 30 g one with ~0.4 N of static precision
                             # grip force (Hiramatsu et al. 2015 PLoS ONE 10(9):e0138506, verified), i.e. this floor is
                             # 4-10x theirs; people do raise grip with the load force of arm movements (Flanagan & Wing
                             # 1993 Exp Brain Res 95:131 [unverified]) and keep a safety margin over the slip force
                             # (Westling & Johansson 1984 Exp Brain Res 53:277)
F_TIP_N = 1.0                # N per digit at closure (CHOSEN): the light-object floor of grip.GripSpec; the soft pads'
                             # measured tip force chatters ~1 N tick to tick, so a lower contact-gate target is not
                             # resolvable (skills/pinch.py PinchGrip)


# ---- geometry ---------------------------------------------------------------------------------------------------------
def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _fib_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def part_points(part: dict, step: float = 0.002) -> np.ndarray:
    """Surface samples (part frame -> object frame) of one catalog part, about `step` m apart."""
    prim = str(part.get("primitive", part.get("type", "box"))).lower()
    s = np.asarray(part.get("size", [0.01]), float)
    if prim == "box":
        hx, hy, hz = (list(s) + [s[-1]] * 3)[:3]
        P = []
        for ax, (a, b, c) in enumerate(((hy, hz, hx), (hx, hz, hy), (hx, hy, hz))):
            na, nb = max(2, int(2 * a / step) + 1), max(2, int(2 * b / step) + 1)
            u, v = np.meshgrid(np.linspace(-a, a, na), np.linspace(-b, b, nb))
            for sgn in (-1.0, 1.0):
                w = np.full(u.size, sgn * c)
                pts = {0: np.c_[w, u.ravel(), v.ravel()], 1: np.c_[u.ravel(), w, v.ravel()],
                       2: np.c_[u.ravel(), v.ravel(), w]}[ax]
                P.append(pts)
        P = np.vstack(P)
    elif prim in ("cylinder", "capsule"):
        r, hl = float(s[0]), float(s[1]) if len(s) > 1 else float(s[0])
        nth = max(12, int(2 * math.pi * r / step))
        nz = max(2, int(2 * hl / step) + 1)
        th = np.linspace(0, 2 * math.pi, nth, endpoint=False)
        zz = np.linspace(-hl, hl, nz)
        T, Z = np.meshgrid(th, zz)
        P = [np.c_[r * np.cos(T.ravel()), r * np.sin(T.ravel()), Z.ravel()]]
        if prim == "cylinder":
            for zc in (-hl, hl):
                for rr in np.linspace(0, r, max(2, int(r / step) + 1)):
                    k = max(1, int(2 * math.pi * rr / step))
                    t2 = np.linspace(0, 2 * math.pi, k, endpoint=False)
                    P.append(np.c_[rr * np.cos(t2), rr * np.sin(t2), np.full(k, zc)])
        else:
            n = max(20, int(4 * math.pi * r * r / step ** 2))
            S = _fib_sphere(n) * r
            P.append(S[S[:, 2] >= 0] + [0, 0, hl])
            P.append(S[S[:, 2] < 0] - [0, 0, hl])
        P = np.vstack(P)
    elif prim in ("sphere", "ellipsoid"):
        a = np.resize(s, 3) if prim == "ellipsoid" else np.full(3, float(s[0]))
        n = max(30, int(4 * math.pi * float(np.mean(a)) ** 2 / step ** 2))
        P = _fib_sphere(n) * a
    else:
        raise ValueError(f"part primitive {prim!r}")
    R = quat_to_mat(part.get("quat", [1, 0, 0, 0]))
    return P @ R.T + np.asarray(part.get("pos", [0, 0, 0]), float)


def _part_volume(part: dict) -> float:
    prim = str(part.get("primitive", part.get("type", "box"))).lower()
    s = np.asarray(part.get("size", [0.01]), float)
    if prim == "box":
        hx, hy, hz = (list(s) + [s[-1]] * 3)[:3]
        return 8 * hx * hy * hz
    if prim == "cylinder":
        return math.pi * s[0] ** 2 * 2 * s[1]
    if prim == "capsule":
        return math.pi * s[0] ** 2 * 2 * s[1] + 4 / 3 * math.pi * s[0] ** 3
    if prim == "sphere":
        return 4 / 3 * math.pi * s[0] ** 3
    a = np.resize(s, 3)
    return 4 / 3 * math.pi * float(np.prod(a))


def object_points(obj: dict, graspable_only: bool = False, step: float = 0.002) -> np.ndarray:
    parts = [p for p in obj.get("parts", []) if (p.get("graspable", True) or not graspable_only)]
    if not parts:
        parts = obj.get("parts", [])
    return np.vstack([part_points(p, step=step) for p in parts])


def object_com(obj: dict) -> np.ndarray:
    if obj.get("com") is not None:
        return np.asarray(obj["com"], float)
    parts = obj.get("parts", [])
    vols = np.array([_part_volume(p) for p in parts])
    pos = np.array([np.asarray(p.get("pos", [0, 0, 0]), float) for p in parts])
    return (vols[:, None] * pos).sum(0) / max(vols.sum(), 1e-12)


def dims(obj: dict) -> np.ndarray:
    """Sorted (descending) extents (m) of the object's principal box (PCA of its surface points)."""
    P = object_points(obj)
    C = P - P.mean(0)
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    ext = np.ptp(C @ Vt.T, axis=0)
    return np.sort(ext)[::-1]


# ---- the selector's question ------------------------------------------------------------------------------------------
def applicable(obj: dict, intent: str = "lift-hold-place") -> float:
    """0 (cannot) .. 1 (the natural human choice) for picking `obj` up with a precision grasp for `intent`. From the
    geometry: compact objects whose largest dimension is <= LARGEST_MAX, or thin rods (<= ROD_WIDTH_MAX across, aspect
    >= ROD_ASPECT_MIN, up to 25 cm long), light enough to hold in the pads (mass <= 0.25 kg, CHOSEN). The catalog's
    `family` / `grasps` raise it when they name this family."""
    if str(obj.get("kind", "free")) not in ("free",):
        return 0.0
    try:
        d = dims(obj)
    except Exception:
        return 0.0
    L, W = float(d[0]), float(d[1])
    m = float(obj.get("mass", 0.05) or 0.05)
    if m > 0.25:
        return 0.0
    rod = W <= ROD_WIDTH_MAX and L >= ROD_ASPECT_MIN * W and L <= 0.25
    if not rod and L <= 0.25:              # a graspable part that is a thin rod (a utensil's handle, a toothbrush's)
        for prt in obj.get("parts", []):
            if not prt.get("graspable", True):
                continue
            try:
                e = np.sort(np.ptp(part_points(prt), axis=0))[::-1]
            except Exception:
                continue
            if e[1] <= ROD_WIDTH_MAX and e[0] >= ROD_ASPECT_MIN * e[1] and e[0] >= 0.04:
                rod = True
                break
    compact = L <= LARGEST_MAX
    if not (rod or compact):
        return 0.0
    score = 0.8 if compact else 0.7
    fam = str(obj.get("family", "")).upper()
    if fam in ("N", "PRECISION"):
        score = 1.0
    elif fam in ("W", "F", "K", "POWER", "FLAT", "HANDLE"):
        score = min(score, 0.4)
    feix = [g.get("feix") for g in obj.get("grasps", []) if isinstance(g, dict)]
    if feix and feix[0] in GRASP_TYPES:
        score = max(score, 0.95)
    if intent in ("pour", "tool_use") and not rod:
        score *= 0.5
    return float(score)


# ---- the pinch site ---------------------------------------------------------------------------------------------------
@dataclass
class Site:
    """A pinch site in the WORLD frame at planning time and in the OBJECT frame (to follow the object): the point on
    the support under the pinch (base), the pinch line's horizontal direction from the thumb's side to the fingers'
    (u_thumb points to the thumb), the half-width, the band's top height above the support."""
    base_w: np.ndarray
    thumb_dir_w: np.ndarray
    half_width: float
    top: float
    base_o: np.ndarray
    thumb_dir_o: np.ndarray
    along_o: np.ndarray
    elongation: float
    score: float
    info: dict = field(default_factory=dict)


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def plan_site(obj: dict, pos, R, z_support: float, toward_xy, *, n_dir: int = 18, band: float = PAD_BAND,
              w_max: float = 0.09, k: int = 3) -> list[Site]:
    """Ranked pinch sites for `obj` at pose (pos, R) on a support at z_support; toward_xy = where the thumb should face
    (the shoulder of the hand that grasps). Returns up to k sites (best first)."""
    pos, R = np.asarray(pos, float), np.asarray(R, float)
    Po = object_points(obj, graspable_only=True)
    W = Po @ R.T + pos
    com_w = R @ object_com(obj) + pos
    xy = W[:, :2]
    c0 = com_w[:2]
    C = xy - xy.mean(0)
    try:
        _, sv, Vt = np.linalg.svd(C, full_matrices=False)
        u_long = Vt[0]
        ext = np.ptp(C @ Vt.T, axis=0)
        elong = float(ext[0] / max(ext[1], 1e-4))
    except np.linalg.LinAlgError:
        u_long, ext, elong = np.array([1.0, 0.0]), np.array([0.0, 0.0]), 1.0
    # candidate centres: the COM's footprint, plus (long objects) points along the long axis within +-20 % of its length
    offs = [0.0]
    if elong >= 2.0:            # long objects: along the long axis over the graspable parts (a utensil's raised handle end)
        proj = (xy - c0) @ u_long
        lo_, hi_ = float(proj.min()) + band, float(proj.max()) - band
        offs += [float(v) for v in np.arange(np.ceil(lo_ / 0.01) * 0.01, hi_ + 1e-9, 0.01) if abs(v) > 1e-6]
    t_xy = np.asarray(toward_xy, float)[:2]
    centres = [(c0 + off * u_long, off) for off in offs]
    # plus the graspable parts' footprint centroid when the COM is off it (a key's COM sits near its bow's edge, a
    # spoon's over its bowl): lines through an off-centre point are not through the part's middle
    g0 = xy.mean(0)
    if float(np.linalg.norm(g0 - c0)) > band:
        centres.append((g0, float((g0 - c0) @ u_long)))
    out = []
    for c, off in centres:
        az_pref = math.degrees(math.atan2(t_xy[1] - c[1], t_xy[0] - c[0]))
        # the narrowest width through this centre: a pinch line much wider than it is not antipodal (an oblique pinch
        # across a box handle pushes the pads along its faces: the knife slipped out on the bench)
        w_min = 1e9
        for i in range(n_dir):
            th_ = math.pi * i / n_dir
            d_ = np.array([math.cos(th_), math.sin(th_)])
            m_ = np.abs((xy - c) @ np.array([-d_[1], d_[0]])) <= band
            if m_.sum() >= 4:
                s_ = (xy - c)[m_] @ d_
                w_min = min(w_min, float(s_.max() - s_.min()))
        for i in range(n_dir):
            th = math.pi * i / n_dir
            d = np.array([math.cos(th), math.sin(th)])
            n = np.array([-d[1], d[0]])
            rel = xy - c
            m = np.abs(rel @ n) <= band
            if m.sum() < 4:
                continue
            s = rel[m] @ d
            lo, hi = float(s.min()), float(s.max())
            w = hi - lo
            if w <= 1e-4 or w > w_max or w > ANTIPODAL_TOL * w_min + 0.001:
                continue
            # the line must pass THROUGH the object at this centre: its midpoint within max(band, w / 4) of it (a COM
            # off the graspable parts, e.g. a spoon's over its bowl, gave oblique lines across the handle's end:
            # bench dinner_spoon R s101, a 22 mm "width" across a 13 mm handle)
            if abs(0.5 * (lo + hi)) > max(band, 0.25 * w):
                continue
            mid = c + d * 0.5 * (lo + hi)
            top = float(W[m, 2].max() - z_support)
            # thumb side: +d or -d, whichever faces the preferred azimuth
            a_p = math.degrees(math.atan2(d[1], d[0]))
            if abs(_wrap180(a_p - az_pref)) <= 90.0:
                ut = d
                dev = abs(_wrap180(a_p - az_pref))
            else:
                ut = -d
                dev = abs(_wrap180(a_p + 180.0 - az_pref))
            # score (lower = better): width (mm), distance from the COM footprint (mm, x0.5), thumb deviation from the
            # preferred side (deg, x0.15): CHOSEN weights
            dcom = float(np.linalg.norm(mid - c0))
            sc = 1e3 * w + 0.5e3 * dcom + 0.15 * dev
            base_w = np.array([mid[0], mid[1], z_support])
            ut3 = np.array([ut[0], ut[1], 0.0])
            al3 = np.array([n[0], n[1], 0.0])
            out.append(Site(base_w=base_w, thumb_dir_w=ut3, half_width=0.5 * w, top=top,
                            base_o=R.T @ (base_w - pos), thumb_dir_o=R.T @ ut3, along_o=R.T @ al3,
                            elongation=elong, score=sc,
                            info={"theta_deg": round(math.degrees(th), 1), "thumb_dev_deg": round(dev, 1),
                                  "dcom_mm": round(1e3 * dcom, 1), "width_mm": round(1e3 * w, 1),
                                  "top_mm": round(1e3 * top, 1), "offset_mm": round(1e3 * off, 1)}))
    out.sort(key=lambda x: x.score)

    def distinct(pool, n):
        sel_ = []
        for s_ in pool:
            if all(np.linalg.norm(s_.base_w - t.base_w) > 0.012 or abs(float(s_.thumb_dir_w @ t.thumb_dir_w)) < 0.94
                   for t in sel_):
                sel_.append(s_)
            if len(sel_) >= n:
                break
        return sel_
    # the best sites overall plus the best TALL ones (top >= H_PAD: where the pad shapes' fingertips stay out of the
    # support, e.g. a utensil's raised handle end), so the planner can prefer a site the pads reach
    sel = distinct(out, k)
    tall = distinct([x for x in out if x.top >= H_PAD], max(2, k // 2))
    for t in tall:
        if all(t is not u for u in sel):
            sel.append(t)
    return sel


def site_primitive(obj: dict, site: Site) -> str:
    """The primitive of the part nearest the site (in the object frame): 'box' sides are flat, the others round."""
    best, dbest = "box", 1e9
    for p in obj.get("parts", []):
        if not p.get("graspable", True):
            continue
        d = float(np.linalg.norm((np.asarray(p.get("pos", [0, 0, 0]), float) - site.base_o)[:2]))
        if d < dbest:
            best, dbest = str(p.get("primitive", "box")).lower(), d
    return best


def stable_heights(obj: dict, pos, R, site: Site, z_support: float, tilt_max_deg: float = WALL_TILT_MAX_DEG,
                   band: float = PAD_BAND, dz: float = 0.001) -> np.ndarray:
    """Heights above the support (m, 1 mm grid) at which both walls of the object across this site's pinch line are
    within tilt_max_deg of vertical: the wall positions along the pinch line per 1 mm height bin (graspable surface
    points within the pad band, sampled at 1 mm), their slope over +-1 mm. A box or an upright cylinder: every height;
    a lying cylinder of radius r: |h - r| <= r sin(tilt_max); an egg: a band about its equator."""
    pos, R = np.asarray(pos, float), np.asarray(R, float)
    P = np.vstack([part_points(p_, step=0.001) for p_ in obj.get("parts", []) if p_.get("graspable", True)
                   and p_.get("primitive") in ("box", "cylinder", "capsule", "sphere", "ellipsoid")] or [np.zeros((0, 3))])
    if len(P) == 0:
        return np.zeros(0)
    W = P @ R.T + pos
    d = np.asarray(site.thumb_dir_w, float)[:2]
    n = np.array([-d[1], d[0]])
    rel = W[:, :2] - np.asarray(site.base_w, float)[:2]
    m = np.abs(rel @ n) <= band
    if m.sum() < 8:
        return np.zeros(0)
    s_ = rel[m] @ d
    z_ = W[m, 2] - z_support
    nb = int(np.ceil(max(float(z_.max()), dz) / dz))
    smax = np.full(nb, np.nan)
    smin = np.full(nb, np.nan)
    idx = np.clip((z_ / dz).astype(int), 0, nb - 1)
    for i in range(nb):
        k = idx == i
        if k.any():
            smax[i], smin[i] = float(s_[k].max()), float(s_[k].min())
    tmax = math.tan(math.radians(tilt_max_deg))
    ok = []
    for i in range(nb):
        lo_, hi_ = max(i - 1, 0), min(i + 1, nb - 1)
        if hi_ == lo_ or np.isnan(smax[[lo_, i, hi_]]).any():
            continue
        span = (hi_ - lo_) * dz
        if (abs(smax[hi_] - smax[lo_]) / span <= tmax and abs(smin[hi_] - smin[lo_]) / span <= tmax):
            ok.append((i + 0.5) * dz)
    return np.asarray(ok, float)


def type_order(site: Site, obj: dict) -> list[int]:
    """Candidate Feix types for the site, preferred first: the size rule (choose_type), then the tip pinch (fingertips
    reach lowest beside a low object), then the palmar pinch."""
    first = choose_type(site, obj)
    out = [first]
    for t in (24, 9):
        if t not in out:
            out.append(t)
    return out


def choose_type(site: Site, obj: dict) -> int:
    """Feix type from the site's width / height, the object's elongation and the cross-section (flat-sided boxes are
    pinched between two faces, round sections take the tripod): CHOSEN thresholds, module constants."""
    w = 2 * site.half_width
    flat = site_primitive(obj, site) == "box"
    if site.elongation >= ROD_ASPECT_MIN and w <= ROD_WIDTH_MAX:
        return 24 if w <= TIP_WIDTH_MAX * 0.75 else 9     # pens, batteries, handles: a pinch across the rod
    if w <= TIP_WIDTH_MAX or site.top <= 0.008:
        return 24
    if w <= TRIPOD_WIDTH[1]:
        return 14                                           # (flat-sided blocks too: the palmar pinch's index could not
    return 27                                               # open past a 25 mm block's top in this hand, rig dev4-dev6)


# ---- hand-model clearance ---------------------------------------------------------------------------------------------
def _hand_geoms(kin, side: str) -> list[int]:
    m = kin.m
    S = "Right" if side == "R" else "Left"
    out = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        bn = m.body(b).name
        if bn.startswith(f"{S}Hand") and (int(m.geom_contype[g]) or int(m.geom_conaffinity[g])):
            out.append(g)
    return out


def finger_low_points(ctx, side: str, q_hand: dict, R_goal, p_goal) -> dict:
    """{geom name: lowest world z} of the hand's colliders with the digits at q_hand and the hand link at (p_goal,
    R_goal): the colliders are taken in the hand frame (finger joints only) and placed analytically."""
    kin = ctx.kin
    q0 = kin.d.qpos.copy()
    out = {}
    try:
        kin.set_commanded(q_hand)
        w = kin.wrist(side)
        Rw, pw = np.asarray(w.R, float), np.asarray(w.p, float)
        m, d = kin.m, kin.d
        Rg, pg = np.asarray(R_goal, float), np.asarray(p_goal, float)
        for g in _hand_geoms(kin, side):
            Rgeom = d.geom_xmat[g].reshape(3, 3)
            pgeom = d.geom_xpos[g]
            Rh = Rg @ Rw.T
            c = pg + Rh @ (pgeom - pw)
            Rn = Rh @ Rgeom
            t = int(m.geom_type[g])
            sz = m.geom_size[g]
            if t == 3:                                         # capsule: segment along local z
                a = Rn[:, 2] * sz[1]
                z = min(c[2] + a[2], c[2] - a[2]) - sz[0]
            elif t == 2:                                       # sphere
                z = c[2] - sz[0]
            elif t == 6:                                       # box
                z = c[2] - float(np.abs(Rn[2, :]) @ sz[:3])
            elif t == 5:                                       # cylinder
                z = c[2] - abs(Rn[2, 2]) * sz[1] - math.sqrt(max(0.0, 1 - Rn[2, 2] ** 2)) * sz[0]
            else:
                z = c[2] - float(m.geom_rbound[g])
            out[m.geom(g).name] = float(z)
    finally:
        kin.d.qpos[:] = q0
        kin._fk()
    return out


def tip_sites_at(ctx, side: str, q_hand: dict, R_goal, p_goal, digits) -> dict:
    """{digit: world point} of the fingertip sites ({S}Hand<Digit>End) with the digits at q_hand and the hand link at
    (p_goal, R_goal) (placed analytically from the hand frame)."""
    kin = ctx.kin
    S = "Right" if side == "R" else "Left"
    names = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
    q0 = kin.d.qpos.copy()
    out = {}
    try:
        kin.set_commanded(q_hand)
        w = kin.wrist(side)
        Rw, pw = np.asarray(w.R, float), np.asarray(w.p, float)
        Rh = np.asarray(R_goal, float) @ Rw.T
        for f_ in digits:
            out[f_] = np.asarray(p_goal, float) + Rh @ (kin.site(f"{S}Hand{names[f_]}End") - pw)
    finally:
        kin.d.qpos[:] = q0
        kin._fk()
    return out


def tip_radii(ctx, side: str, digits) -> dict:
    """{digit: radius (m) of its distal collider} from the hand model (fallback R_TIP; thumb 5.5 mm, fingers ~4 mm in
    hand v3)."""
    S = "Right" if side == "R" else "Left"
    nm = {"thumb": "Thumb3", "index": "Index4", "middle": "Middle4", "ring": "Ring4", "little": "Pinky4"}
    out = {}
    for f_ in digits:
        try:
            out[f_] = float(ctx.kin.m.geom(f"{S}Hand{nm[f_]}_c0").size[0])
        except Exception:
            out[f_] = R_TIP
    return out


def seek_aperture(ctx, side: str, shape, view, h: float, az: float, pts_w: np.ndarray, digits, margin: float = 0.008,
                  grid=None, ctr=None) -> tuple[float, dict]:
    """The most closed aperture a in [-1, 0] at which, with the hand at the contact pose, every digit's fingertip site
    is at least `margin` (horizontally) outside the object's footprint (its points at the live pose), so the open pads
    come down BESIDE the object, not on it. -> (a, {a: min distance mm})."""
    g = shape.wrist_for(view, region=(h, az))
    xy = np.asarray(pts_w, float)[:, :2]
    rec = {}
    grid = grid if grid is not None else (0.0, -0.15, -0.3, -0.45, -0.6, -0.8, -1.0)
    rad = tip_radii(ctx, side, digits)
    # the hand goes to the contact pose PLUS the centring shift (TripodPinch's home_off): without it the thumb planned
    # 1.6 mm clear of an AA battery came down 3 mm into its shoulder (R s101, ctr 3.1 mm toward it)
    p_c = np.asarray(g.p, float) + (np.zeros(3) if ctr is None else np.asarray(ctr, float))
    for a in grid:
        tips = tip_sites_at(ctx, side, shape.at(float(a)), g.R, p_c, digits)
        # the collider's SURFACE clearance: the end site is on the distal collider's axis end, its sides reach its
        # radius around it (the 5.5 mm thumb at a 5.6 mm site distance sat on an AA battery's shoulder: R s101)
        dmin = min(float(np.min(np.linalg.norm(xy - t[:2], axis=1))) - rad[f_] for f_, t in tips.items())
        rec[float(a)] = round(1e3 * dmin, 1)
        if dmin >= margin:
            return float(a), rec
    # none clears the margin: the aperture with the most clearance (opening can bring a long digit's tip over a long
    # object: aa_battery R s101 had 5.6 mm at a = 0 and 2.2 mm at a = -1, and the hand sat on the battery)
    return float(max(rec, key=lambda k: rec[k])), rec


def open_posture(ctx, side: str, shape, view, h: float, az: float, digits, margin: float = 0.010, lift: float = 0.0,
                 iters: int = 25, eps: float = 0.02, lam: float = 0.01, out_dirs: dict | None = None) -> tuple[dict, dict]:
    """Hand targets with each digit's fingertip site `margin` (m) further out from the site's axis than at contact
    (horizontally, `lift` m higher), the wrist at the contact pose: the pre-contact opening sized from the object
    (the pad shapes' own preshape barely moves the thumb). Damped least squares per digit on its own actuators, from the
    shape's preshape, inside the shape's joint ranges. -> (targets, {digit: residual mm})."""
    g = shape.wrist_for(view, region=(h, az))
    q_c = shape.at(1.0)
    tips_c = tip_sites_at(ctx, side, q_c, g.R, g.p, digits)
    base = np.asarray(view.base, float)
    q = dict(shape.at(0.0))
    res = {}
    pre = f"{side}_"
    for f_ in digits:
        names = [k for k in q if k.startswith(f"{pre}{f_}_")]
        if not names:
            continue
        tc = tips_c[f_]
        out = tc[:2] - base[:2]
        if out_dirs is not None and f_ in out_dirs:
            # away from the centre unless that points back across the pinch line: a palmar pinch's thumb END sits past
            # the site's centre at closure, so "away from the centre" pointed INTO the object (AA battery: the opened
            # thumb had 3.3 mm less clearance than the preshape); then the digit's side of the line (thumb +,
            # fingers -)
            sd = np.asarray(out_dirs[f_], float)[:2]
            if float(out @ sd) < 0.3 * float(np.linalg.norm(out)) * max(float(np.linalg.norm(sd)), 1e-9):
                out = sd
        nrm = float(np.linalg.norm(out))
        out = out / nrm if nrm > 1e-6 else np.zeros(2)
        target = tc + np.array([out[0] * margin, out[1] * margin, lift])
        for _ in range(iters):
            x = tip_sites_at(ctx, side, q, g.R, g.p, (f_,))[f_]
            e = target - x
            if float(np.linalg.norm(e)) < 0.0007:
                break
            J = np.zeros((3, len(names)))
            for j, n in enumerate(names):
                q2 = dict(q)
                q2[n] = q[n] + eps
                J[:, j] = (tip_sites_at(ctx, side, q2, g.R, g.p, (f_,))[f_] - x) / eps
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(3), e)
            dq = np.clip(dq, -0.25, 0.25)
            for j, n in enumerate(names):
                lo, hi = shape.lo.get(n, -np.inf), shape.hi.get(n, np.inf)
                q[n] = float(np.clip(q[n] + dq[j], lo, hi))
        res[f_] = round(1e3 * float(np.linalg.norm(target - tip_sites_at(ctx, side, q, g.R, g.p, (f_,))[f_])), 1)
    return q, res


def center_shift(ctx, side: str, shape, view, h: float, az: float, digits, rho_pad: float = 0.0013,
                 lam: float = 0.002, clip: float = 0.006) -> np.ndarray:
    """World-frame horizontal shift of the contact pose that centres the closed digits' fingertip sites on the site
    (each at radius + rho_pad from its axis), regularised (ridge lam, m) and clipped to `clip` m. Replaces the
    hand layer's tripod_center_offset for this family: with two nearly opposed digits that least-squares problem is
    singular across the pinch line and returned 45-60 mm shifts (AA battery, tip pinch, rig dev4)."""
    g = shape.wrist_for(view, region=(h, az))
    tips = tip_sites_at(ctx, side, shape.at(1.0), g.R, g.p, digits)
    base = np.asarray(view.base, float)
    r = float(view.radius_at(h))
    rows, rhs = [], []
    for t in tips.values():
        v = t[:2] - base[:2]
        rho = float(np.linalg.norm(v))
        if rho < 1e-4:
            continue
        rows.append(v / rho)
        rhs.append(r + rho_pad - rho)
    if len(rows) < 2:
        return np.zeros(3)
    A, b = np.array(rows), np.array(rhs)
    d = np.linalg.solve(A.T @ A + (lam / max(r, 1e-3)) ** 2 * np.eye(2), A.T @ b)
    n = float(np.linalg.norm(d))
    if n > clip:
        d = d * clip / n
    return np.array([d[0], d[1], 0.0])


STEEP_DEG = 65.0             # deg: the distal phalanx's angle from the horizontal in a tip contact (CHOSEN; people
                             # pick small flat objects with near-vertical fingertips, the nail side toward the table)
STEEP_MIN_DEG = 40.0         # deg: the least steepness a digit may end with when its target is re-solved on position alone
                             # (CHOSEN: flatter, the distal pad rather than the end meets a low object's wall)
R_TIP = 0.004                # m: the distal phalanx collider's radius at the tip (hand v3 index 3.98 mm, thumb 5.5 mm;
                             # read per digit from the model where it matters)


DISTAL = {"thumb": "Thumb3", "index": "Index4", "middle": "Middle4", "ring": "Ring4", "little": "Pinky4"}


def tip_frames_at(ctx, side: str, q_hand: dict, R_goal, p_goal, digits) -> dict:
    """{digit: (fingertip end site, distal link origin)} in the world with the digits at q_hand and the hand link at
    (p_goal, R_goal)."""
    kin = ctx.kin
    S = "Right" if side == "R" else "Left"
    names = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
    q0 = kin.d.qpos.copy()
    out = {}
    try:
        kin.set_commanded(q_hand)
        w = kin.wrist(side)
        Rw, pw = np.asarray(w.R, float), np.asarray(w.p, float)
        Rh = np.asarray(R_goal, float) @ Rw.T
        for f_ in digits:
            e = kin.site(f"{S}Hand{names[f_]}End")
            o = np.asarray(kin.body_pose(f"{S}Hand{DISTAL[f_]}").p, float)
            out[f_] = (np.asarray(p_goal, float) + Rh @ (e - pw), np.asarray(p_goal, float) + Rh @ (o - pw))
    finally:
        kin.d.qpos[:] = q0
        kin._fk()
    return out


def solve_tips(ctx, side: str, g, q0: dict, targets: dict, lo: dict, hi: dict, iters: int = 30, eps: float = 0.02,
               lam: float = 0.01, steep: dict | None = None, w_dir: float = 0.6) -> tuple[dict, dict]:
    """Digit joints that put each digit's fingertip site ({S}Hand<Digit>End: the end of the distal collider) on its
    target (world) with the hand link at g (Pose); with steep = {digit: unit vector}, the distal phalanx is also aimed
    along it (end -> distal link origin, weight w_dir): damped least squares per digit on its own actuators from q0,
    inside [lo, hi]. -> (targets dict, {digit: end residual mm})."""
    q = dict(q0)
    res = {}
    pre = f"{side}_"

    def feat(qq, f_):
        e, o = tip_frames_at(ctx, side, qq, g.R, g.p, (f_,))[f_]
        if steep is None or f_ not in steep:
            return e, e
        L = float(np.linalg.norm(o - e))
        return e, e + w_dir * (o - e - L * np.asarray(steep[f_], float))

    for f_, target in targets.items():
        names = [k for k in q if k.startswith(f"{pre}{f_}_")]
        T = np.asarray(target, float)
        for _ in range(iters):
            e, d = feat(q, f_)
            err = np.r_[T - e, (T - d) if steep is not None and f_ in steep else np.zeros(3)]
            if float(np.linalg.norm(err[:3])) < 0.0005 and float(np.linalg.norm(err[3:])) < 0.002:
                break
            J = np.zeros((6, len(names)))
            for j, n in enumerate(names):
                q2 = dict(q)
                q2[n] = q[n] + eps
                e2, d2 = feat(q2, f_)
                J[:3, j] = (e2 - e) / eps
                J[3:, j] = (d2 - d) / eps
            dq = np.clip(J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), err), -0.25, 0.25)
            for j, n in enumerate(names):
                q[n] = float(np.clip(q[n] + dq[j], lo.get(n, -np.inf), hi.get(n, np.inf)))
        res[f_] = round(1e3 * float(np.linalg.norm(T - feat(q, f_)[0])), 1)
    return q, res


def tip_targets(view, r: float, dirs: dict, h_t: float, inward: float = 0.0, r_tip: float = R_TIP,
                z_min: float = 0.0004) -> dict:
    """Fingertip-end targets for a TIP contact at height h_t on a band of half-width r about the site axis: each
    digit's distal collider end just outside the wall along its direction (dirs: digit -> horizontal unit vector from the
    axis), its end hemisphere touching the wall at h_t (or, for an object lower than the hemisphere, its top edge with
    the tip resting on the support), pressed `inward` m into it (the squeeze)."""
    base = np.asarray(view.base, float)
    out = {}
    for f_, u in dirs.items():
        u = np.asarray(u, float)
        if h_t - r_tip >= z_min:
            z_e, d = h_t - r_tip, r_tip
        else:                                 # the hemisphere (resting on the support) meets the top edge at height h_t
            z_e = z_min
            dz = r_tip - (h_t - z_min)
            d = math.sqrt(max(r_tip ** 2 - dz ** 2, 0.0))
        p = base + u * (r + d - inward)
        p[2] = base[2] + z_e
        out[f_] = p
    return out


def tip_shape(ctx, side: str, gtype: int, site, view, az: float, digits, table_clear: float = 0.002,
              squeeze_m: float = 0.003, open_m: float = 0.010, open_lift: float = 0.008, n_h: int = 6, h_ok=None):
    """A tip-contact pinch for LOW objects (the pad shapes put the fingertip 7-15 mm below the pad contact, so on a
    pill, a key or a utensil handle lying on the table their fingers would be inside it): the wrist from the pad shape
    at a searched height, each digit's fingertip END placed on the object's side (tip_targets) by a per-digit IK, the
    preshape opened `open_m` outward and `open_lift` up, the squeeze `squeeze_m` inward. The wrist height is the one
    with the smallest worst residual whose other colliders (palm, proximal phalanges, idle digits) clear the support by
    table_clear. -> (HandShape copy, h_wrist, diag)."""
    import dataclasses
    r = float(site.half_width)
    top = float(site.top)
    h_t = max(min(top - 0.0008, 0.6 * top), 0.0005) if top < 2 * R_TIP else min(max(R_TIP + 0.0012, 0.5 * top), top - 0.0015)
    if h_ok is not None and len(h_ok):
        h_t = float(np.clip(h_t, float(np.min(h_ok)), float(np.max(h_ok))))
    z_s = float(view.base[2])
    best = None
    diag = []
    for h_w in np.linspace(max(0.3 * top, 0.001), top + 0.012, n_h):
        sh0 = make_shape(ctx, side, gtype, r, float(h_w), None)
        g = sh0.wrist_for(view, region=(float(h_w), az))
        q_c0 = sh0.at(1.0)
        tips0 = tip_sites_at(ctx, side, q_c0, g.R, g.p, digits)
        base = np.asarray(view.base, float)
        dirs = {}
        for f_, t in tips0.items():
            v = t[:2] - base[:2]
            n = float(np.linalg.norm(v))
            dirs[f_] = np.array([v[0] / n, v[1] / n, 0.0]) if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        # the distal phalanx steep (STEEP_DEG from horizontal, leaning back over the digit's own side): its end, not
        # its side, meets the object, so the collider stays above the support
        st = {f_: np.array([u[0] * math.cos(math.radians(STEEP_DEG)), u[1] * math.cos(math.radians(STEEP_DEG)),
                            math.sin(math.radians(STEEP_DEG))]) for f_, u in dirs.items()}
        q_c, res = solve_tips(ctx, side, g, q_c0, tip_targets(view, r, dirs, h_t), sh0.lo, sh0.hi, steep=st)
        low = finger_low_points(ctx, side, q_c, g.R, g.p)
        tipgeoms = {f"{('Right' if side == 'R' else 'Left')}Hand{x}" for x in ("Thumb3", "Index4", "Middle4", "Ring4", "Pinky4")}
        z_other = min((z for k_, z in low.items() if k_.split("_")[0] not in tipgeoms), default=1.0) - z_s
        worst = max(res.values())
        ok = z_other >= table_clear
        diag.append((round(1e3 * h_w, 1), worst, round(1e3 * z_other, 1)))
        key = (0 if ok else 1, worst if ok else -z_other)
        if best is None or key < best[0]:
            best = (key, h_w, sh0, g, q_c, dirs, res)
    _, h_w, sh0, g, q_c, dirs, res = best
    st = {f_: np.array([u[0] * math.cos(math.radians(STEEP_DEG)), u[1] * math.cos(math.radians(STEEP_DEG)),
                        math.sin(math.radians(STEEP_DEG))]) for f_, u in dirs.items()}
    # a digit whose end misses its target with the steepness enforced (the index: ~4 mm in EVERY bench plan,
    # pen / pencil / straw / pill / knife / key / spoon, and its tip then never reached the wall: the squeeze is 3 mm)
    # is re-solved on position alone, kept if its distal phalanx stays >= STEEP_MIN_DEG steep and the other colliders
    # still clear the support
    refined = {}
    for f_ in list(res):
        if res[f_] <= 1.5:
            continue
        q2, r2 = solve_tips(ctx, side, g, q_c, {f_: tip_targets(view, r, dirs, h_t)[f_]}, sh0.lo, sh0.hi, steep=None)
        e_, o_ = tip_frames_at(ctx, side, q2, g.R, g.p, (f_,))[f_]
        v_ = o_ - e_
        elev = math.degrees(math.asin(float(np.clip(v_[2] / max(float(np.linalg.norm(v_)), 1e-9), -1, 1))))
        low2 = finger_low_points(ctx, side, q2, g.R, g.p)
        tipg = {f"{('Right' if side == 'R' else 'Left')}Hand{x}" for x in ("Thumb3", "Index4", "Middle4", "Ring4", "Pinky4")}
        z_o2 = min((z for k_, z in low2.items() if k_.split("_")[0] not in tipg), default=1.0) - z_s
        if r2[f_] < res[f_] - 0.5 and elev >= STEEP_MIN_DEG and z_o2 >= table_clear:
            q_c, res = q2, dict(res, **r2)
            st.pop(f_, None)
            refined[f_] = {"res_mm": r2[f_], "steep_deg": round(elev, 1)}
    q_sq, _ = solve_tips(ctx, side, g, q_c, tip_targets(view, r, dirs, h_t, inward=squeeze_m), sh0.lo, sh0.hi, steep=st)
    q_pre, _ = solve_tips(ctx, side, g, q_c, {f_: t + np.array([0, 0, open_lift]) for f_, t in
                                               tip_targets(view, r, dirs, h_t, inward=-open_m).items()}, sh0.lo, sh0.hi,
                          steep=st)
    keys = list(sh0.q_pre)
    full = lambda q: {k: float(q.get(k, sh0.q_closed.get(k, 0.0))) for k in keys}
    opts = dict(sh0.options)
    opts["_table"] = [(0.0, full(q_pre)), (1.0, full(q_c))]
    opts["tip_contact"] = {"h_t": h_t, "h_wrist": float(h_w)}
    shape = dataclasses.replace(sh0, q_open=full(q_pre), q_pre=full(q_pre), q_closed=full(q_c), q_squeezed=full(q_sq),
                                options=opts)
    return shape, float(h_w), {"h_t_mm": round(1e3 * h_t, 1), "h_wrist_mm": round(1e3 * h_w, 1), "res_mm": res,
                               "grid": diag, "refined": refined}


def rim_follow(ctx, side: str, shape, view, h: float, az: float, gtype: int, k: float = 1.0) -> tuple:
    """Opt-in (tune rim_follow = k): the ring (27) / ring + little (12) placed NEXT TO the middle finger round
    the object's axis. The pad IK's even-spacing term puts them round the far side of a wide object (a 66 mm can:
    ring 115 deg past the thumb, its tip 19 mm above the top on the bench). Here every posture of the shape
    (table, squeezed, open) gets each extra digit's fingertip end (per-digit IK, solve_tips) at the middle fingertip's
    end turned about the axis by j x k x (middle - index azimuth), j = 1, 2. -> (HandShape copy, diag)."""
    import dataclasses
    g = shape.wrist_for(view, region=(h, az))
    base = np.asarray(view.base, float)
    ax = np.asarray(view.axis, float)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-9)

    def rot(v, a):
        return (v * math.cos(a) + np.cross(ax, v) * math.sin(a) + ax * float(ax @ v) * (1.0 - math.cos(a)))

    def azm(p):
        v = np.asarray(p, float) - base
        e1 = np.array([1.0, 0.0, 0.0]) - ax * ax[0]
        e1 = e1 / max(float(np.linalg.norm(e1)), 1e-9)
        return math.atan2(float(np.cross(e1, v) @ ax), float(e1 @ v))
    extra = ("ring",) if int(gtype) == 27 else ("ring", "little")
    tq = shape.at(1.0)
    t0 = tip_sites_at(ctx, side, tq, g.R, g.p, ("index", "middle"))
    d = (azm(t0["middle"]) - azm(t0["index"]) + math.pi) % (2 * math.pi) - math.pi
    res = {}

    def fix(q):
        tm = tip_sites_at(ctx, side, q, g.R, g.p, ("middle",))["middle"]
        tg = {f_: base + rot(tm - base, (j + 1) * float(k) * d) for j, f_ in enumerate(extra)}
        q2, r2 = solve_tips(ctx, side, g, q, tg, shape.lo, shape.hi)
        for f_, v in r2.items():
            res[f_] = max(res.get(f_, 0.0), v)
        return {kk: float(q2.get(kk, q[kk])) for kk in q}
    opts = dict(shape.options)
    if opts.get("_table"):
        opts["_table"] = [(c, fix(dict(q))) for c, q in opts["_table"]]
    new = dataclasses.replace(shape, q_pre=fix(dict(shape.q_pre)), q_closed=fix(dict(shape.q_closed)),
                              q_squeezed=fix(dict(shape.q_squeezed)), q_open=fix(dict(shape.q_open)), options=opts)
    return new, {"spacing_deg": round(math.degrees(d), 1), "k": float(k), "res_mm": res}


def with_open(shape, q_open: dict):
    """A copy of the HandShape whose a = -1 posture is q_open (a in [-1, 0] blends it into the preshape)."""
    import dataclasses
    full = dict(shape.q_open)
    full.update({k: v for k, v in q_open.items() if k in full})
    return dataclasses.replace(shape, q_open=full)


# ---- the frame the pad shapes are placed on ---------------------------------------------------------------------------
def site_view(ctx, name: str, site: Site, radius: float):
    """An ObjectView-like frame at the site, following the object's live pose: base = the point on the support under
    the pinch, axis = the support's normal (up), radius_at = the half-width."""
    o = ctx.scene.obj(name)
    Ro = np.asarray(o.R, float)
    base = np.asarray(o.pos, float) + Ro @ site.base_o
    base[2] = site.base_w[2] if abs(float(Ro[2, 2])) > 0.9 else base[2]
    return SimpleNamespace(base=base, pos=base, axis=np.array([0.0, 0.0, 1.0]), height=site.top,
                           radius_at=lambda h: radius, extra={}, name=name, mass=float(o.mass))


def thumb_az_deg(site: Site) -> float:
    """The thumb pad's azimuth about the up axis in the grasping convention (0 = world +x)."""
    return math.degrees(math.atan2(site.thumb_dir_w[1], site.thumb_dir_w[0]))


def opposition_state(ctx, side: str, name: str, digits, view_fn, touch_N: float = 0.5, two_min_deg: float = 140.0,
                     gap_max_deg: float = 200.0, other_max_N: float = 1.0):
    """(ok, info) for a pad pinch about the site: every digit's distal link touches the object (>= touch_N), the
    contact points opposed about the site's axis (2 digits: >= two_min_deg apart; more: the largest azimuth gap <=
    gap_max_deg), no other hand link pressing more than other_max_N (CHOSEN limits)."""
    from hoigenbench.skills import _b2util as U
    S = U.SIDE_LINK[side]
    tips = {f"{S}Hand{U.TIP_LINKS[f]}": f for f in digits}
    frc = {f: 0.0 for f in digits}
    pts = {f: [] for f in digits}
    others: dict = {}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b != name or not a.startswith(S + "Hand"):
                continue
            f = tips.get(a.split("_")[0])
            if f is None:
                others[a] = others.get(a, 0.0) + float(c["force"])
            else:
                frc[f] += float(c["force"])
                pts[f].append((float(c["force"]), np.asarray(c["point"], float)))
    missing = [f for f in digits if frc[f] < touch_N]
    oth = [k_ for k_, v in others.items() if v >= other_max_N]
    v = view_fn(ctx)
    base = np.asarray(v.base, float)
    az = []
    for f in digits:
        if not pts[f]:
            continue
        w = np.array([q for q, _ in pts[f]])
        pm = (np.array([q for _, q in pts[f]]) * w[:, None]).sum(0) / max(w.sum(), 1e-9)
        az.append(math.atan2(pm[1] - base[1], pm[0] - base[0]))
    gap = 360.0
    if len(az) >= 2:
        a = np.sort(np.mod(az, 2 * np.pi))
        gap = math.degrees(max(float(np.max(np.diff(a))) if len(a) > 1 else 0.0, 2 * np.pi - (a[-1] - a[0])))
    if len(digits) == 2:
        opp_ok = len(az) == 2 and (360.0 - gap) >= two_min_deg
    else:
        opp_ok = len(az) == len(digits) and gap <= gap_max_deg
    ok = not missing and not oth and opp_ok
    return ok, {"forces": frc, "missing": missing, "others": oth, "gap_deg": gap}


def hand_on_support(ctx, side: str, min_N: float = 0.3, support: str = "table") -> bool:
    """A link of this hand presses the support (the table) with at least min_N (descent stop for low objects)."""
    S = "Right" if side == "R" else "Left"
    tot = 0.0
    for c in ctx.obs["contacts"]:
        a, b = c["a"], c["b"]
        if (a == support and b.startswith(S + "Hand")) or (b == support and a.startswith(S + "Hand")):
            tot += float(c["force"])
    return tot >= min_N


# ---- the planner --------------------------------------------------------------------------------------------------------
DIGITS = {24: ("thumb", "index"), 9: ("thumb", "index"), 14: ("thumb", "index", "middle"),
          27: ("thumb", "index", "middle", "ring"), 16: ("thumb", "index"),
          12: ("thumb", "index", "middle", "ring", "little")}     # 12 (precision disk): only via tune gtype


def _shoulder_xy(info: dict, side: str) -> np.ndarray:
    try:
        li = info["link_names"]
        p = np.asarray(info.get("init_link_pos", {}).get("RightArm" if side == "R" else "LeftArm"), float)
        if p.size == 3:
            return p[:2]
    except Exception:
        pass
    return np.array([0.17 if side == "R" else -0.17, -0.35])


def make_shape(ctx, side: str, gtype: int, half_width: float, h: float, tilt_deg: float | None = None):
    hm = ctx.hands[side]
    if gtype == 14:
        kw = {"h": h, "preload": (0.004, 0.004)}
        if tilt_deg:
            kw["axis_tilt_deg"] = float(tilt_deg)
        return hm.shape("tripod", radius=half_width, **kw)
    return hm.shape("pinch", radius=half_width, h=h, gtype=int(gtype if gtype in (24, 9, 33, 27, 12) else 24))


def contact_height(ctx, side: str, gtype: int, site: Site, view, az: float, tilt_deg: float | None,
                   table_clear: float = TABLE_CLEAR, n: int = 7, h_ok=None) -> tuple[float, dict]:
    """The pad height above the support for this site: the band's mid-height, raised until every finger collider of
    the closed shape clears the support by table_clear (from the hand model at the contact pose), and capped at
    top - TOP_MARGIN (or the mid-height if the object is lower than that); h_ok (stable_heights) given: kept inside
    the heights where both walls are near vertical. -> (h, diag)."""
    r = site.half_width
    top = site.top
    h_hi = max(top - TOP_MARGIN, 0.5 * top)
    h_mid = 0.5 * top if gtype != 14 else min(0.55 * top, h_hi)
    if h_ok is not None and len(h_ok):
        lo_ok, hi_ok = float(np.min(h_ok)), float(np.max(h_ok))
        h_mid, h_hi = float(np.clip(h_mid, lo_ok, hi_ok)), float(np.clip(h_hi, lo_ok, hi_ok))
    grid = np.linspace(min(h_mid, h_hi), max(h_hi, h_mid), n) if h_hi > h_mid else np.array([h_mid])
    diag = []
    z_s = float(view.base[2])
    best = None
    for h in grid:
        sh = make_shape(ctx, side, gtype, r, float(h), tilt_deg)
        g = sh.wrist_for(view, region=(float(h), az))
        low = finger_low_points(ctx, side, sh.at(1.0), g.R, g.p)
        zmin = min(low.values()) - z_s
        diag.append((round(1e3 * float(h), 1), round(1e3 * zmin, 1), min(low, key=low.get)))
        if zmin >= table_clear:
            best = float(h)
            break
    if best is None:                     # the object is lower than the fingertips can reach beside it: the highest pad
        best = float(grid[-1])           # height (the caller reports it; the bench sees the table contact)
    return best, {"grid": diag, "h_mm": round(1e3 * best, 1)}


def plan(ctx, obj: dict, name: str, side: str, tune: dict | None = None) -> dict:
    """The grasp plan at the current state: {site, gtype, h, az, shape, view, digits, diag}."""
    tune = dict(tune or {})
    o = ctx.scene.obj(name)
    z_s = float(ctx.scene.support_z(np.asarray(o.pos, float)[:2]))
    sh_xy = tune.get("toward_xy")
    if sh_xy is None:
        try:
            sh_xy = np.asarray(ctx.hands[side].shoulder, float)[:2]
        except Exception:
            sh_xy = _shoulder_xy(ctx.info, side)
    sites = plan_site(obj, o.pos, o.R, z_s, sh_xy, k=int(tune.get("n_sites", 3)))
    if not sites:
        raise RuntimeError(f"precision: no pinch site on {name}")
    best = None
    tried = []
    # the pad height is the lowest at which the colliders clear the support by table_clear; table_clear may be
    # negative (the descent stops when a fingertip touches): a 45-deg tripod put at the cap's top (13.5 of 16 mm) for a
    # 4 mm clearance left the middle pad above the cap (bench seeds 2, 3)
    tc = float(tune.get("table_clear", TABLE_CLEAR))
    for site in sites:
        r = site.half_width
        view_fn = (lambda c, s=site, rr=r: site_view(c, name, s, rr))
        view = view_fn(ctx)
        az = thumb_az_deg(site)
        types = [int(tune["gtype"])] if tune.get("gtype") else type_order(site, obj)
        h_ok = (stable_heights(obj, o.pos, o.R, site, z_s, float(tune.get("wall_tilt_deg", WALL_TILT_MAX_DEG)))
                if tune.get("wall_tilt_deg", WALL_TILT_MAX_DEG) else None)
        pick = None
        for i_t, gt in enumerate(types):
            # the size rule's type unless its fingers would go below the support even at the highest pad height; then
            # the type whose fingers end highest (the descent also stops on a fingertip touching the support)
            tl = tune.get("tilt_deg", 45.0 if gt == 14 else None)
            if tune.get("h_from_top") is not None:
                # opt-in (the from-above rim grasp): the pads h_from_top under the object's top, where the pad
                # IK assumes the top to be (pad_solve's cap_h = h + 6 mm keeps the palm and proximal links above it);
                # the default (contact_height) puts them at the lowest height clearing the support, e.g. a can's
                # mid-height, with the palm then planned 6 mm above that height, inside the can
                hh = float(site.top) - float(tune["h_from_top"])
                sh_ = make_shape(ctx, side, gt, site.half_width, hh, tl)
                g_ = sh_.wrist_for(view, region=(hh, az))
                low_ = finger_low_points(ctx, side, sh_.at(1.0), g_.R, g_.p)
                hdd = {"grid": [(round(1e3 * hh, 1), round(1e3 * (min(low_.values()) - float(view.base[2])), 1),
                                 min(low_, key=low_.get))], "h_mm": round(1e3 * hh, 1),
                       "h_from_top_mm": round(1e3 * float(tune["h_from_top"]), 1)}
            else:
                hh, hdd = contact_height(ctx, side, gt, site, view, az, tl, table_clear=tc, h_ok=h_ok)
            zc = next((g_[1] for g_ in hdd["grid"] if g_[0] == hdd["h_mm"]), -1e9)
            cand = (zc, gt, tl, hh, hdd)
            if i_t == 0 and zc >= 0.0:
                pick = cand
                break
            if pick is None or zc > pick[0] + 1.0:
                pick = cand
        zc, gtype, tilt, h, hd = pick
        mode = "pad"
        tip_d = None
        if zc < 1e3 * float(tune.get("pad_min_clear", PAD_MIN_CLEAR)) and gtype in (24, 9) and tune.get("tip_mode", True):
            # a LOW object: the pad shapes' fingertips would end below the support; the tip-contact shape instead
            shape, h, tip_d = tip_shape(ctx, side, gtype, site, view, az, DIGITS[gtype],
                                        open_m=float(tune.get("open_margin", 0.010)),
                                        open_lift=float(tune.get("open_lift", 0.006)) + 0.002, h_ok=h_ok)
            op_res = None
            mode = "tip"
        else:
            shape0 = make_shape(ctx, side, gtype, r, h, tilt)
            if tune.get("all_digits") and gtype in PAD_ALL_DIGITS:
                # opt-in: every digit of the pad solve is a grip channel (HandModel's pad shapes make only the
                # thumb, index and middle channels for 27 / 12; the ring / little then sit at the idle effort)
                chs = tuple(f"{side}_{f_}" for f_ in PAD_ALL_DIGITS[gtype])
                shape0 = dataclasses.replace(shape0, channels=chs, idle=tuple(c_ for c_ in shape0.idle if c_ not in chs))
            rim_d = None
            if tune.get("rim_follow") and gtype in (27, 12):
                shape0, rim_d = rim_follow(ctx, side, shape0, view, h, az, gtype, float(tune["rim_follow"]))
            if tune.get("sized_open", True):
                # (out_dirs = the site's pinch line was tried in v0.4: it opened the tripod's index / middle fully and
                # the middle then closed 21 mm beside the earbud, 0 / 6 vs 2 / 6 with the radial opening; off by
                # default, tune "open_along_line")
                ut_ = np.asarray(site.thumb_dir_w, float)
                q_op, op_res = open_posture(ctx, side, shape0, view, h, az, DIGITS[gtype],
                                            margin=float(tune.get("open_margin", 0.010)),
                                            lift=float(tune.get("open_lift", 0.006)),
                                            out_dirs=({f_: (ut_ if f_ == "thumb" else -ut_) for f_ in DIGITS[gtype]}
                                                      if tune.get("open_along_line", False) else None))
                shape = with_open(shape0, q_op)
            else:
                shape, op_res = shape0, None
        ctr = center_shift(ctx, side, shape, view, h, az, DIGITS[gtype]) if tune.get("center", True) else np.zeros(3)
        g = shape.wrist_for(view, region=(h, az))
        sol = None
        try:
            from hoigenbench.skills import _b2util as U
            sol = U.solve_arm(ctx, side, np.asarray(g.p, float) + ctr, g.R, iters=150, trunk=bool(tune.get("trunk", False)),
                              margin_deg=float(tune.get("ik_margin_deg", 3.0)))
            ik_mm, ik_deg = 1e3 * float(sol.pos_err_m), math.degrees(float(sol.rot_err_rad))
            q_goal = {k_: float(v_) for k_, v_ in sol.targets.items()}
        except Exception:
            ik_mm, ik_deg, q_goal = 0.0, 0.0, None
        ctx.kin.set_commanded(ctx.cmd.targets)
        rec = {"site": site.info, "gtype": gtype, "mode": mode, "h_mm": round(1e3 * h, 1), "az": round(az, 1),
               "ik_mm": round(ik_mm, 1), "ik_deg": round(ik_deg, 1), "clear": hd, "open_res_mm": op_res, "tip": tip_d,
               "center_mm": np.round(1e3 * ctr, 2).tolist(), **({"rim_follow": rim_d} if mode == "pad" and rim_d else {})}
        tried.append(rec)
        # feasible IK first, then a site the pad shapes reach without the tip mode (their fingers clear the support),
        # then the site score (width, distance from the centre of mass, thumb side)
        key = (ik_mm > 8.0 or ik_deg > 8.0, mode == "tip", site.score)
        if best is None or key < best[0]:
            best = (key, dict(site=site, gtype=gtype, h=h, az=az, shape=shape, view_fn=view_fn, tilt=tilt, ctr=ctr, q_goal=q_goal,
                              digits=DIGITS[gtype], diag=rec))
    out = best[1]
    out["tried"] = tried
    return out


PAD_ALL_DIGITS = {27: ("thumb", "index", "middle", "ring"), 12: ("thumb", "index", "middle", "ring", "little")}


TUNE = {
    "table_clear": TABLE_CLEAR, "pre_up": PRE_UP, "open_margin": 0.010, "open_lift": 0.006, "seek_margin": 0.003,
    "F_tip_N": F_TIP_N, "F_floor_N": F_HOLD_N, "stiff_hand": 0.8, "mu": 0.8, "arrive_mm": 2.0, "seek_mm_s": 50.0,
    "seek_over_m": 0.020, "home_ki": 4.0, "support_stop_N": 0.3, "stop_lift_m": 0.0, "center": True, "n_sites": 5,
    "tilt_deg": 25.0,           # tripod frame tilt (deg): 25 held 7/8 cap seeds where 45 (an earlier re-pinch) held 1/3
    "wall_tilt_deg": WALL_TILT_MAX_DEG,     # pad / tip contact heights only where the walls are near vertical (0: off)
    "grip_a_min": -1.0,         # the hold's per-digit depth floor (shape units; PinchGrip's default 0.6 jolted early digits)
    "trunk": True,              # the bench's spot (0.13, 0.22) +- 3 cm is 35 mm beyond the seated arm's reach without a lean
}
VERSION = "0.7"   # v0.7: the sweep pinch for low objects (section below)
TUNED_ON: list = ["screw_cap_28mm", "pill_tablet", "house_key", "ballpoint_pen", "toothbrush", "dinner_fork", "dinner_spoon", "table_knife", "aa_battery"]             # catalog objects tuned on (filled as tuning happens; the bench report splits them out)


def grasp_steps_v05(obj: dict, name: str, side: str, ctx, tune: dict | None = None):
    """The family's steps (API v1, hoigenbench/grasp/API.md section 2): ctx = the policy's SkillContext on its first
    tick. The plan (site, Feix type, contact height, sized opening, centring) is made now from obs; the steps follow
    the object's live pose. Lanes: `side` (arm), f"{side}_hand" (the hold)."""
    from hoigenbench.grasp import api
    from hoigenbench.skills.context import Status
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.pinch import PinchHold, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Reach

    tune = {**TUNE, **dict(tune or {})}
    S = side
    if getattr(ctx, "cmd", None) is None:
        from hoigenbench.skills.context import Command, GRIPS, STIFF
        info = ctx.info
        ctx.cmd = Command(np.asarray(info["init_targets"], float).copy(), np.ones(len(STIFF)), np.zeros(len(GRIPS)),
                          {n: i for i, n in enumerate(info["actuator_names"])})
    if getattr(ctx, "obs", None) is not None:
        ctx.scene.update(ctx.obs)
        try:
            ctx.kin.sync(ctx.obs["mj_qpos"])
        except Exception:
            pass
    p = plan(ctx, obj, name, S, tune)
    sh, vf, dg = p["shape"], p["view_fn"], p["digits"]
    ctx.blackboard[f"pinch_shape_{name}"] = sh
    ctx.blackboard[f"precision_plan_{name}"] = p

    # the pre-grasp height: PRE_UP above the contact pose, or more for a tall object, so that the open fingers (their
    # tips ~10 mm under the pad contact) arrive >= 10 mm over its top (an egg lying, 43 mm tall, pinched at 24 mm: the
    # reach rolled it 45 deg, bench egg_large R s1 / s101)
    pre_up = max(float(tune["pre_up"]), float(p["site"].top) - float(p["h"]) + float(tune.get("pre_top_m", 0.020)))

    def pre_goal(cc):
        # the pre-grasp pose: the contact pose straight up the site's axis (the descent that follows is vertical, so
        # the open pads come down beside the object)
        v_ = vf(cc)
        g_ = sh.wrist_for(v_, region=(p["h"], p["az"]))
        return Pose(np.asarray(g_.p, float) + p["ctr"] + np.asarray(v_.axis, float) * pre_up, g_.R,
                    getattr(g_, "meta", None) or {})

    p0_xy = np.asarray(ctx.scene.obj(name).pos, float)[:2].copy()

    class _Pinch(TripodPinch):
        """The shared pinch with this plan's options; the seek aperture is sized when it starts (from obs)."""

        def start(self, cc):
            o = cc.scene.obj(name)
            pts = object_points(obj) @ np.asarray(o.R, float).T + np.asarray(o.pos, float)
            a_seek, arec = seek_aperture(cc, S, sh, vf(cc), p["h"], p["az"], pts, dg, margin=float(tune["seek_margin"]),
                                         ctr=p["ctr"],
                                         grid=(0.0, -0.25, -0.5, -0.75, -1.0))
            self.a_seek = a_seek
            cc.mark(skill="precision", event="seek_aperture", a=a_seek, dmin_mm=arec)
            super().start(cc)

        def step(self, cc):
            st = super().step(cc)
            if st in (Status.DONE, Status.FAILED):
                # where the fingertips ARE at the end of the closure, in the live site frame (along the pinch line from
                # the site's centre toward the thumb, across it, above the support) and how far the object moved since
                # planning: the bench evidence for "a digit closed past / above / short of the object"
                try:
                    o_ = cc.scene.obj(name)
                    Ro = np.asarray(o_.R, float)
                    ut = Ro @ np.asarray(p["site"].thumb_dir_o, float)
                    ut[2] = 0.0
                    ut /= max(float(np.linalg.norm(ut)), 1e-9)
                    un = np.array([-ut[1], ut[0], 0.0])
                    b_ = np.asarray(vf(cc).base, float)
                    nm_ = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring"}
                    Sn = "Right" if S == "R" else "Left"
                    geo = {}
                    cc.kin.sync(cc.obs["mj_qpos"])          # the measured pose (the policy's own per-tick sync)
                    for f_ in dg:
                        rel = np.asarray(cc.kin.site(f"{Sn}Hand{nm_[f_]}End"), float) - b_
                        geo[f_] = [round(1e3 * float(rel @ ut), 1), round(1e3 * float(rel @ un), 1), round(1e3 * float(rel[2]), 1)]
                    cc.mark(skill="precision", event="tips_geom", status=str(st), tips_mm=geo,
                            half_width_mm=round(1e3 * p["site"].half_width, 1),
                            obj_moved_mm=round(1e3 * float(np.linalg.norm(np.asarray(o_.pos, float)[:2] - p0_xy)), 1))
                except Exception as e_:
                    cc.mark(skill="precision", event="tips_geom_error", err=str(e_)[:120])
            if st == Status.DONE and tune.get("unpress", True):
                # the descent's command sits a few mm under the hand (sag compensation, run past the contact pose), so
                # the pads press the object into the support (a 3 g cap at 0.9 N on the table); at the lift it then
                # popped out from under the pads (bench seeds 2, 5). The arm command moves to where the hand
                # IS before the lift (PinchRelease's unpress, at the grasp)
                from hoigenbench.skills import _b2util as U
                from hoigenbench.skills.pinch import sync_driver
                p_m, R_m = U.hand_pose(cc, S)
                sol = U.solve_arm(cc, S, p_m, R_m, **dict(self.ik_kw))
                U.apply_targets(cc, sol.targets)
                sync_driver(cc, S, p_m, R_m, sol)
                cc.mark(skill="precision", event="unpress")
            return st

    tip = p["diag"].get("mode") == "tip"
    # pad mode: an earlier re-pinch's arm settings (6 mm command overrun, 6 deg IK margins, warm IK) held 6 / 8 cap
    # seeds against 4 / 8 with the tip mode's (20 mm, 3 deg, pulled to the planned posture), which the low objects need
    # to get the hand down at all (bench)
    seek_over = float(tune["seek_over_m"]) if tip else float(tune.get("seek_over_pad_m", 0.006))
    ik_margin = float(tune.get("ik_margin_deg", 3.0)) if tip else float(tune.get("ik_margin_pad_deg", 6.0))
    use_qnom = bool(tune.get("ik_qnom", True)) and tip
    pk = dict(F_tip_N=float(tune["F_tip_N"]), touch_hold=True, k_force=0.6, window_s=2.0, seek_through_N=2.0,
              timeout_s=6.0, center=False, home_off=p["ctr"], arrive_mm=float(tune["arrive_mm"]),
              seek_mm_s=float(tune["seek_mm_s"]), az=p["az"], region_h=p["h"], fingers=dg, view_fn=vf, min_tips=len(dg),
              home_ki=float(tune["home_ki"]), seek_over_m=seek_over,
              state_fn=lambda cc, tips: opposition_state(cc, S, name, dg, vf),
              stop_fn=lambda cc: hand_on_support(cc, S, float(tune["support_stop_N"])),
              stop_lift_m=float(tune["stop_lift_m"]),
              ik_kw=dict({"trunk": bool(tune.get("trunk", False)), "margin_deg": ik_margin},
                         **({"q_nom": p["q_goal"], "w_nom": 5e-3} if (p.get("q_goal") and use_qnom) else {})))
    pk.update(tune.get("pinch_kw") or {})
    # a_min: PinchGrip's depth floor (default 0.6 shape units) is ABOVE the closing depth of a digit that touched early
    # (earbud thumb -0.29, collar ring index 0.03, egg middle 0.47: bench), so at the hand-over that digit
    # jumped 0.3-0.9 units inward in one tick and squeezed the object out (all tips 0 N within 0.3-0.45 s); floor it
    # at its own closing depth - 0.3 instead (PinchGrip's other bound)
    gk = dict(F_floor=float(tune["F_floor_N"]), stiff_hand=float(tune["stiff_hand"]), mu=float(tune["mu"]),
              a_min=float(tune.get("grip_a_min", -1.0)))
    gk.update(tune.get("grip_kw") or {})
    size = 2 * p["site"].half_width
    steps = [
        Step(f"{S}_reach", Reach(S, goal=pre_goal, shape=sh, size=size, obj=name, other_arm_clear=0.005, stiff_arrive=1.0,
                                 trunk=bool(tune.get("trunk", False)),
                                 **dict({"tilt_fail_deg": 181.0} if p["site"].elongation >= ROD_ASPECT_MIN else {},
                                        **dict(tune.get("reach_kw") or {}))), lane=S),
        Step(f"{S}_pinch", _Pinch(S, name, sh, **pk), lane=S, after=f"{S}_reach"),
        Step(f"{S}_hold", PinchHold(S, name, sh, grip_mode="depth", **gk), lane=f"{S}_hand", after=f"{S}_pinch",
             until=api.hold_until(name)),
    ]

    from hoigenbench.skills.transport import Place

    class _Place(Place):
        """transport.Place, also DONE when a fingertip rests on the support with the object still and at most near_m
        above it: a pinch low on a small object reaches the table with the fingertips first (the default Place then
        timed out at 6 s on 2 of 8 cap seeds on the bench); the release drops it that last millimetre or two."""

        def step(self, cc):
            st = super().step(cc)
            if st != Status.RUNNING:
                return st
            o = cc.scene.obj(name)
            gap = float(o.base[2]) - float(cc.scene.support_z(np.asarray(o.pos, float)[:2]))
            still = float(np.linalg.norm(o.vel[:3])) < 0.02
            # a light object's weight (a 3 g cap: 0.03 N) never reaches Place's 0.3 N support threshold: on the support
            # (within place_near_m), still and upright after the descent counts as placed, with or without a
            # fingertip on the table
            if (cc.t >= getattr(self, "t_end", 1e9) and still and gap <= float(tune.get("place_near_m", 0.004))
                    and o.tilt_deg < 8.0):
                self.hand_since = getattr(self, "hand_since", None) or cc.t
                if cc.t - self.hand_since >= 0.2:
                    cc.mark(skill="precision", event="placed_on_fingertips", gap_mm=round(1e3 * gap, 1),
                            tilt_deg=round(float(o.tilt_deg), 1))
                    return Status.DONE
            else:
                self.hand_since = None
            return st

    m_g = 9.81 * float(obj.get("mass", 0.05) or 0.05)

    def place(n: str, spot_xy, yaw_deg, *, after: str) -> list:
        return [Step(n, _Place(S, name, spot_xy=[float(spot_xy[0]), float(spot_xy[1])], trunk=False,
                               support_N=min(0.3, 0.5 * m_g)), lane=S, after=after, overlap_s=0.2)]

    def release(after: str) -> list:
        return [Step(f"{S}_release", PinchRelease(S, name, sh, soft=True, unpress=True), lane=S, after=after,
                     when=api.step_over(f"{S}_hold"))]

    meta = {k_: v for k_, v in p["diag"].items()}
    meta["type_name"] = TYPE_NAMES.get(p["gtype"])
    meta["tried"] = p["tried"]
    return api.GraspSteps(steps=steps, hold_step=f"{S}_hold", release=release, grasped_step=f"{S}_pinch", place=place,
                          grasp_type=int(p["gtype"]), shape=sh, meta=meta)

# ======================================================================================================================
# v0.7: low objects (the sweep pinch; promoted from a dev module, the code unchanged except that v0.5's names are this
# module's; the dev module's docstring:)
# precision family v0.7 candidate.
#
# = precision.py v0.5 for compact objects (its grasp_steps, unchanged) + a new pipeline for LOW objects (top <= 15 mm:
# pills, keys, pens, pencils, straws, batteries, toothbrushes, utensils, letter openers): the SWEEP PINCH, the way people
# pick a pen or a coin off a table - the open fingertips are set down on the table beside the object and slide toward
# each other along it until each meets the object (the first to touch stops while the other comes in), then the pinch
# is trimmed to a per-digit force and the object is lifted in it.
#
# Planning (from obs at the first tick, the policy rule):
# 1. Sites (`low_sites`): antipodal pinch lines from the parts' own geometry - box parts across a pair of parallel faces,
#    lying cylinders / capsules across their axis, upright discs / spheres through the centre; centres along long parts
#    every 10 mm and at the centre of mass's projection; scored by width, distance from the centre of mass (the lever a
#    two-digit pinch cannot hold) and thumb side.
# 2. Hand frame (`low_frame`): the pad pinch frame at the site (thumb toward its side of the line), the tips centred on
#    the contact point, then turned about the contact point: pitch (fingers flatter, wrist lower and nearer the body) and
#    yaw (the hand turned against the pinch line, e.g. thumb medial on a utensil lying toward the body). Each candidate
#    is screened by the arm's IK (trunk lean allowed), then the fingers are solved per digit (fingertip END on targets
#    along a straight line at the contact height, distal phalanx steep) for the open / contact / squeeze postures; the
#    first natural candidate whose fingers reach, whose other colliders clear the table and whose open tips clear the
#    object is used.
# 3. Execution (`SweepPinch`): reach to a pre-grasp straight above the contact pose (vertical final approach), descend
#    with the hand open until a fingertip touches the table (or arrives); an unplanned touch of the object on the way
#    down is a corrective sub-movement (back up 10 mm, shift 3 mm away from the touching digit, descend again; up to 2),
#    then the per-digit sweep along the table (a table-force guard and a fingertip-height servo keep the tips grazing
#    the table), contact-gated, then the per-digit force trim, the opposition check, unpress. The hold is v0.5's
#    (PinchHold depth mode).
LOW_TOP_MAX = 0.015          # m: objects at most this tall take the sweep pinch (CHOSEN: the cap, 16 mm, keeps v0.5's
                             # pad tripod, 13 / 18; every object <= 14.5 mm failed it, 0 / 162 on the bench)

TUNE.update({
    "low_mode": True,          # the sweep pinch for objects <= LOW_TOP_MAX tall
    "low_open_m": 0.010,       # m: the open fingertips this far outside the object's wall (beyond the collider radius)
    "low_close_in_m": 0.002,   # m: the contact posture's fingertip END this far inside the wall (closure is gated)
    "low_squeeze_m": 0.005,    # m: the a = 2 posture this far inside the wall
    "low_tip_z_min": 0.0004,   # m: lowest fingertip END height above the support
    "low_pitch": (0.0, 15.0, 30.0, -15.0),      # deg: hand frame pitch candidates (+ = fingers flatter)
    "low_yaw": (0.0, -25.0, 25.0, -50.0, 50.0, -75.0, 75.0),   # deg: hand frame yaw candidates about the vertical
    "low_pre_up": 0.090,       # m: pre-grasp above the contact pose (35 mm: the reach's 3 cm overshoot at the far seeds put
                               # the index on the pen at 23 N, pen s1; 60 mm: the reach's transport still swung the
                               # open index 11 mm over the table and flung the pen, R s112 / s116)
    "low_reach_kw": {"approach_v_max": 0.15},   # the slower straight-in (Reach opt-in)
    "low_seek_mm_s": 60.0,
    "low_touch_N": 0.15,       # N: a fingertip touch of the object (gates the closure; a light object moves at ~mu m g)
    "low_close_s": 0.7,        # s: the sweep from open to the contact posture
    "low_F_tip_N": 1.0,
    "low_max_corr": 2,
    "low_ik_mm": 6.0,          # arm IK screen: position (mm) / orientation (deg) error
    "low_ik_deg": 6.0,
    "low_n_sites": 4,
    "low_res_mm": 2.0,         # per-digit fingertip IK residual limit
    "low_clear_m": 0.0015,     # non-tip colliders above the support
    "low_tip_clear_m": -0.0008,  # tip colliders (incl. pads) above the support (the servo keeps them grazing it)
    "low_open_clear_m": 0.003, # open fingertip colliders this far from the object's footprint
    "low_digits": 2,           # 2: thumb + index (tip pinch); 3: + middle
})


def is_low(obj: dict) -> bool:
    try:
        return float(object_points(obj)[:, 2].max()) <= LOW_TOP_MAX
    except Exception:
        return False


# ---- geometry helpers ---------------------------------------------------------------------------------------------
def _hz(v):
    v = np.array([float(v[0]), float(v[1]), 0.0])
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def rot_axis(axis, ang_rad: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang_rad) * K + (1 - math.cos(ang_rad)) * K @ K


def heading(R) -> float:
    """Yaw (rad) of a rotation: the object x axis projected on the horizontal (a rod rolling about its x axis keeps it)."""
    R = np.asarray(R, float)
    x = R[:, 0]
    if abs(x[2]) > 0.9:
        x = R[:, 1]
    return math.atan2(float(x[1]), float(x[0]))


def _grid(lo, hi, step):
    if hi < lo:
        return [0.5 * (lo + hi)]
    n = int(math.floor((hi - lo) / step + 1e-9))
    off = 0.5 * ((hi - lo) - n * step)
    return [lo + off + i * step for i in range(n + 1)]


# ---- 1. antipodal sites from the parts' geometry ------------------------------------------------------------------
def low_sites(obj: dict, pos, R, z_s: float, toward_xy, *, band: float = PAD_BAND, step: float = 0.010,
              w_max: float = 0.060, w_com: float = 1.0, w_dev: float = 0.10, k: int = 4) -> list:
    """Ranked pinch sites (both thumb sides) for a low object. Lines: box parts across each pair of vertical faces
    (centres along the other horizontal axis), lying cylinders / capsules across the axis (centres along it),
    upright cylinders / spheres / ellipsoids through the centre (every 15 deg; an ellipsoid along its horizontal
    principal axes). The width is measured on EVERY part's surface points inside the pad band (a line that also
    crosses a non-graspable part is as wide as both); the line must pass through the object at its centre. Score
    (lower = better, CHOSEN weights): width (mm) + w_com x distance of the centre from the centre of mass (mm) +
    w_dev x thumb deviation from the shoulder direction (deg)."""
    pos, R = np.asarray(pos, float), np.asarray(R, float)
    allP = object_points(obj) @ R.T + pos
    com = R @ object_com(obj) + pos
    t_xy = np.asarray(toward_xy, float)[:2]
    lines = []                                    # (centre 3D, d horizontal unit, part name, h_eq)
    for part in obj.get("parts", []):
        if not part.get("graspable", True):
            continue
        prim = str(part.get("primitive", part.get("type", "box"))).lower()
        s = np.asarray(part.get("size", [0.01]), float)
        Rp = R @ quat_to_mat(part.get("quat", [1, 0, 0, 0]))
        cp = R @ np.asarray(part.get("pos", [0, 0, 0]), float) + pos
        nm = part.get("name", prim)
        if prim == "box":
            half = (list(s) + [s[-1]] * 3)[:3]
            kv = int(np.argmax(np.abs(Rp[2, :])))
            hor = [i for i in range(3) if i != kv]
            for i in hor:
                j = [x for x in hor if x != i][0]
                d = _hz(Rp[:, i])
                ax = Rp[:, j]
                if d is None:
                    continue
                L = float(half[j])
                ts = _grid(-L + band, L - band, step)
                tc = float(np.clip((com - cp) @ ax, -L + band, L - band))
                ts = sorted(set([round(t, 4) for t in ts] + [round(tc, 4)]))
                for t in ts:
                    c = cp + t * ax
                    lines.append((c, d, nm, float(c[2] - z_s)))
        elif prim in ("cylinder", "capsule"):
            ax = Rp[:, 2]
            r, hl = float(s[0]), float(s[1]) if len(s) > 1 else float(s[0])
            if abs(float(ax[2])) < 0.7:
                a = _hz(ax)
                d = np.array([-a[1], a[0], 0.0])
                L = hl
                ts = _grid(-L + band, L - band, step)
                tc = float(np.clip((com - cp) @ ax, -L + band, L - band))
                ts = sorted(set([round(t, 4) for t in ts] + [round(tc, 4)]))
                for t in ts:
                    c = cp + t * ax
                    lines.append((c, d, nm, float(c[2] - z_s)))
            else:
                for th in range(0, 180, 15):
                    d = np.array([math.cos(math.radians(th)), math.sin(math.radians(th)), 0.0])
                    lines.append((cp.copy(), d, nm, float(cp[2] - z_s)))
        else:                                     # sphere / ellipsoid
            dirs = []
            if prim == "ellipsoid":
                kv = int(np.argmax(np.abs(Rp[2, :])))
                dirs = [_hz(Rp[:, i]) for i in range(3) if i != kv]
            else:
                dirs = [np.array([math.cos(math.radians(th)), math.sin(math.radians(th)), 0.0]) for th in range(0, 180, 15)]
            for d in dirs:
                if d is not None:
                    lines.append((cp.copy(), d, nm, float(cp[2] - z_s)))
    out = []
    xy = allP[:, :2]
    for c, d, nm, h_eq in lines:
        n = np.array([-d[1], d[0]])
        rel = xy - c[:2]
        m = np.abs(rel @ n) <= band
        if m.sum() < 4:
            continue
        sv = rel[m] @ d[:2]
        lo, hi = float(sv.min()), float(sv.max())
        w = hi - lo
        if w <= 1e-4 or w > w_max or abs(0.5 * (lo + hi)) > max(band, 0.25 * w):
            continue
        mid = c[:2] + d[:2] * 0.5 * (lo + hi)
        top = float(allP[m, 2].max() - z_s)
        dcom = float(np.linalg.norm(mid - com[:2]))
        az_pref = math.degrees(math.atan2(t_xy[1] - mid[1], t_xy[0] - mid[0]))
        for sgn in (1.0, -1.0):
            ut = sgn * d
            a_t = math.degrees(math.atan2(ut[1], ut[0]))
            dev = abs(_wrap180(a_t - az_pref))
            sc = 1e3 * w + w_com * 1e3 * dcom + w_dev * dev
            base_w = np.array([mid[0], mid[1], z_s])
            ut3 = np.array([ut[0], ut[1], 0.0])
            al3 = np.array([-ut[1], ut[0], 0.0])
            out.append(Site(base_w=base_w, thumb_dir_w=ut3, half_width=0.5 * w, top=top,
                            base_o=R.T @ (base_w - pos), thumb_dir_o=R.T @ ut3, along_o=R.T @ al3,
                            elongation=1.0, score=sc,
                            info={"part": nm, "theta_deg": round(math.degrees(math.atan2(d[1], d[0])) % 180, 1),
                                  "thumb_dev_deg": round(dev, 1), "dcom_mm": round(1e3 * dcom, 1),
                                  "width_mm": round(1e3 * w, 1), "top_mm": round(1e3 * top, 1),
                                  "h_eq_mm": round(1e3 * h_eq, 2), "h_eq": h_eq}))
    out.sort(key=lambda x: x.score)
    sel = []
    for s_ in out:
        if all(np.linalg.norm(s_.base_w - t.base_w) > 0.006 or float(s_.thumb_dir_w @ t.thumb_dir_w) < 0.94 for t in sel):
            sel.append(s_)
        if len(sel) >= 2 * k:
            break
    return sel


# ---- 2. the hand frame and the sweep postures ---------------------------------------------------------------------
def _site_view(base, r, top, name, mass):
    base = np.asarray(base, float)
    return SimpleNamespace(base=base, pos=base, axis=np.array([0.0, 0.0, 1.0]), height=top,
                           radius_at=lambda h: r, extra={}, name=name, mass=mass)


def _tip_geoms(side: str) -> set:
    S = "Right" if side == "R" else "Left"
    return {f"{S}Hand{x}" for x in ("Thumb3", "Index4", "Middle4", "Ring4", "Pinky4")}


def _low_points(ctx, side, q, Rw, p, z_s):
    low = finger_low_points(ctx, side, q, Rw, p)
    tg = _tip_geoms(side)
    z_tip = min((z for k_, z in low.items() if k_.split("_")[0] in tg), default=1.0) - z_s
    z_oth = min((z for k_, z in low.items() if k_.split("_")[0] not in tg), default=1.0) - z_s
    worst = min(((z, k_) for k_, z in low.items() if k_.split("_")[0] not in tg), default=(1.0, ""))
    return z_tip, z_oth, worst[1]


def digit_colliders(ctx, side: str, q_hand: dict, R_goal, p_goal, digit: str) -> list:
    """[(kind, centre, half-axis vector, radius)] of the digit's distal colliders (capsule + pad spheres) with the
    digits at q_hand and the hand link at (p_goal, R_goal), placed analytically from the hand frame."""
    kin = ctx.kin
    S = "Right" if side == "R" else "Left"
    body = f"{S}Hand{DISTAL[digit]}"
    q0 = kin.d.qpos.copy()
    out = []
    try:
        kin.set_commanded(q_hand)
        w = kin.wrist(side)
        Rw, pw = np.asarray(w.R, float), np.asarray(w.p, float)
        Rh = np.asarray(R_goal, float) @ Rw.T
        m, d = kin.m, kin.d
        for g in range(m.ngeom):
            if m.body(int(m.geom_bodyid[g])).name.split("_")[0] != body:
                continue
            if not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g])):
                continue
            c = np.asarray(p_goal, float) + Rh @ (d.geom_xpos[g] - pw)
            Rn = Rh @ d.geom_xmat[g].reshape(3, 3)
            t_, sz = int(m.geom_type[g]), m.geom_size[g]
            if t_ == 3:
                out.append(("capsule", c, Rn[:, 2] * sz[1], float(sz[0])))
            elif t_ == 2:
                out.append(("sphere", c, np.zeros(3), float(sz[0])))
            else:
                out.append(("sphere", c, np.zeros(3), float(m.geom_rbound[g])))
    finally:
        kin.d.qpos[:] = q0
        kin._fk()
    return out


def first_contact(cols: list, pts: np.ndarray, u_out, x_max: float = 0.02, dx: float = 0.00025):
    """The digit's colliders swept in along -u_out from x_max outside: (x at first touch, the object point touched).
    pts: object surface points near the site (world)."""
    u = np.asarray(u_out, float)
    xs = np.arange(x_max, -0.004, -dx)
    best = None
    for x in xs:
        dmin, pmin = 1e9, None
        for kind, c, a, r in cols:
            cc = c + u * x
            if kind == "capsule":
                v = pts - (cc - a)
                L2 = float(a @ a) * 4.0
                t = np.clip((v @ (2 * a)) / max(L2, 1e-12), 0.0, 1.0)
                cl = (cc - a) + t[:, None] * (2 * a)[None, :]
                dd = np.linalg.norm(pts - cl, axis=1) - r
            else:
                dd = np.linalg.norm(pts - cc, axis=1) - r
            k = int(np.argmin(dd))
            if dd[k] < dmin:
                dmin, pmin = float(dd[k]), pts[k]
        if dmin <= 0.0:
            return float(x), pmin
        best = (float(x), pmin)
    return None, None


def _elev_deg(ctx, side, q, g, f_):
    e_, o_ = tip_frames_at(ctx, side, q, g.R, g.p, (f_,))[f_]
    v_ = o_ - e_
    return math.degrees(math.asin(float(np.clip(v_[2] / max(float(np.linalg.norm(v_)), 1e-9), -1, 1))))


def low_frame(ctx, side: str, site: Site, name: str, obj: dict, tune: dict, digits=("thumb", "index"),
              steep_deg: float = 60.0, steep_min: float = 35.0) -> dict | None:
    """The hand frame + sweep postures for one site (see the module docstring), or None when no candidate passes.
    -> {shape, p, R (wrist at the contact pose), z_e, c, diag}."""
    from hoigenbench.skills import _b2util as U
    from hoigenbench.skills.kin import Pose
    o = ctx.scene.obj(name)
    r = float(site.half_width)
    z_s = float(site.base_w[2])
    rt = tip_radii(ctx, side, digits)
    h_eq = float(site.info.get("h_eq", 0.5 * site.top))
    z_e = max(float(tune["low_tip_z_min"]), h_eq - 0.85 * float(np.mean(list(rt.values()))))
    c = np.asarray(site.base_w, float) + np.array([0.0, 0.0, z_e])
    view = _site_view(site.base_w, r, site.top, name, float(o.mass))
    az = thumb_az_deg(site)
    gt = 24 if len(digits) == 2 else 14
    sh0 = make_shape(ctx, side, gt, r, 0.008, 25.0 if gt == 14 else None)
    g0 = sh0.wrist_for(view, region=(0.008, az))
    q_c0 = sh0.at(1.0)
    tips = tip_sites_at(ctx, side, q_c0, g0.R, g0.p, digits)
    mid = np.mean([tips[f] for f in digits], axis=0)
    p0 = np.asarray(g0.p, float) + (c - mid)
    R0 = np.asarray(g0.R, float)
    fwd = _hz(c - p0)
    if fwd is None:
        fwd = np.array([0.0, 1.0, 0.0])
    kax = np.cross(fwd, [0.0, 0.0, 1.0])
    ut = np.asarray(site.thumb_dir_w, float)
    alg = np.array([-ut[1], ut[0], 0.0])
    dirs = {"thumb": ut}
    offs = {"thumb": 0.0}
    if len(digits) == 2:
        dirs["index"], offs["index"] = -ut, 0.0
    else:                                          # tripod across a rod: index and middle side by side along it
        sgn = 1.0 if float(alg @ (np.asarray(tips["index"]) - np.asarray(tips["middle"]))) >= 0 else -1.0
        dirs["index"], offs["index"] = -ut, 0.006 * sgn
        dirs["middle"], offs["middle"] = -ut, -0.006 * sgn

    def targets(dd: dict) -> dict:
        return {f: c + dirs[f] * dd[f] + alg * offs[f] for f in digits}

    d_open = {f: r + rt[f] + float(tune["low_open_m"]) for f in digits}
    d_cont = {f: max(r - float(tune["low_close_in_m"]), 0.0) for f in digits}
    d_sq = {f: max(r - float(tune["low_squeeze_m"]), -0.002) for f in digits}
    sdeg = {f: float((tune.get("low_steep_by") or {}).get(f, steep_deg)) for f in digits}
    st = {f: np.array([dirs[f][0] * math.cos(math.radians(sdeg[f])), dirs[f][1] * math.cos(math.radians(sdeg[f])),
                       math.sin(math.radians(sdeg[f]))]) for f in digits}
    # candidates: pitch x yaw about the contact point, screened by the arm's IK (trunk allowed)
    cands = []
    q_keep = ctx.kin.d.qpos.copy()
    ko = None
    if tune.get("low_ik_keepouts", True):
        # the screen solves with the arm's keep-outs (table, body, other arm), as the Reach will: a frame the plain
        # solve reached was "ik_infeasible" for the Reach with the forearm 8.9 mm inside its table margin (pen
        # L s112)
        try:
            from hoigenbench.skills.reach import keep_outs
            ko = keep_outs(ctx, side, exclude=(name,))
        except Exception:
            ko = None
    for beta in tune["low_pitch"]:
        for gamma in tune["low_yaw"]:
            Rr = rot_axis([0, 0, 1], math.radians(gamma)) @ rot_axis(kax, math.radians(beta))
            p = c + Rr @ (p0 - c)
            Rw = Rr @ R0
            try:
                sol = U.solve_arm(ctx, side, p, Rw, iters=80, trunk=bool(tune.get("trunk", True)), margin_deg=3.0,
                                  restarts=False)
                e_mm, e_deg = 1e3 * float(sol.pos_err_m), math.degrees(float(sol.rot_err_rad))
                if ko and e_mm <= float(tune["low_ik_mm"]):
                    # the keep-outs at the PRE-GRASP (the Reach's goal; at the contact pose the fingertips are on the
                    # table by design: screening the contact pose with the table keep-out pushed the choice to awkward
                    # yawed frames that then lost the pen, s117)
                    sol2 = U.solve_arm(ctx, side, p + np.array([0.0, 0.0, float(tune["low_pre_up"])]), Rw, iters=80,
                                       trunk=bool(tune.get("trunk", True)), margin_deg=3.0, restarts=False, keep_out=ko)
                    e_mm = max(e_mm, 1e3 * float(sol2.pos_err_m))
                    e_deg = max(e_deg, math.degrees(float(sol2.rot_err_rad)))
                lean = sum(abs(v) for v in (getattr(sol, "lean_deg", None) or {}).values())
            except Exception:
                e_mm, e_deg, lean = 999.0, 999.0, 0.0
            ok = e_mm <= float(tune["low_ik_mm"]) and e_deg <= float(tune["low_ik_deg"])
            cost = abs(beta) / 20.0 + abs(gamma) / 30.0 + 0.02 * lean
            cands.append({"beta": beta, "gamma": gamma, "p": p, "R": Rw, "ik_mm": round(e_mm, 1), "ik_deg": round(e_deg, 1),
                          "ok": ok, "cost": cost})
    ctx.kin.d.qpos[:] = q_keep
    ctx.kin._fk()
    ctx.kin.set_commanded(ctx.cmd.targets)
    cands.sort(key=lambda x: (not x["ok"], x["cost"] if x["ok"] else x["ik_mm"]))
    tried = []
    pts_xy = (object_points(obj) @ np.asarray(o.R, float).T + np.asarray(o.pos, float))[:, :2]
    Sn = "Right" if side == "R" else "Left"
    tip_clear = float(tune.get("low_tip_target_m", 0.0003))
    # the contact height: the digits' first contact (swept in along the line) at the section's equator, a little
    # below it on round sections (the squeeze then cradles the object: contacts above it squeezed the pen and the
    # toothbrush down and out of the pinch in the lift), at mid-height on flat faces; never lower than
    # the support allows
    prim = None
    for prt in obj.get("parts", []):
        if prt.get("name") == site.info.get("part"):
            prim = str(prt.get("primitive", "box")).lower()
    rnd = prim in ("cylinder", "capsule", "sphere", "ellipsoid")
    contact_h = (h_eq - float(tune.get("low_below_eq", 0.15)) * min(h_eq, r)) if rnd else h_eq
    if not tune.get("low_contact_h", True):
        contact_h = None
    allp = object_points(obj, step=0.001) @ np.asarray(o.R, float).T + np.asarray(o.pos, float)
    rel_ = allp[:, :2] - np.asarray(site.base_w, float)[:2]
    alg2 = np.array([-ut[1], ut[0]])
    pts_near = allp[(np.abs(rel_ @ alg2) <= 0.012)]
    cinfo = {}
    # joint bounds for the per-digit IK: the shape's ranges, the thumb kept inside the hand v3 comfort envelope (CMC
    # joints >= 6.5 deg from their range ends, MCP / IP inside the pad window: HandShape.thumb_ok's test)
    from hoigenbench.skills.hand import THUMB_WINDOWS
    lo_b, hi_b = dict(sh0.lo), dict(sh0.hi)
    mg = math.radians(6.5)
    for j in ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex"):
        k_ = f"{side}_{j}"
        if k_ not in lo_b:
            continue
        l_, h_ = lo_b[k_] + mg, hi_b[k_] - mg
        if j in THUMB_WINDOWS["pad"]:
            wl, wh = THUMB_WINDOWS["pad"][j]
            l_, h_ = max(l_, math.radians(wl + 0.5)), min(h_, math.radians(wh - 0.5))
        if l_ < h_:
            lo_b[k_], hi_b[k_] = l_, h_
    if tune.get("low_thumb_free"):
        lo_b, hi_b = dict(sh0.lo), dict(sh0.hi)

    def digit_low(q, Rw, p):
        low = finger_low_points(ctx, side, q, Rw, p)
        return {f_: min((z for k_, z in low.items() if k_.split("_")[0] == f"{Sn}Hand{DISTAL[f_]}"), default=1.0) - z_s
                for f_ in digits}

    def solve_level(g, q0, dd, steep, iters=30, contact_h=None):
        """Per-digit IK of the END targets at the contact height, each digit's target then raised until the digit's
        lowest collider point (distal capsule and pad) is tip_clear above the support (2 passes)."""
        dz = {f_: 0.0 for f_ in digits}
        q, res = q0, {}
        for _ in range(4 if contact_h is not None else 3):
            T = {f_: t_ + np.array([0.0, 0.0, dz[f_]]) for f_, t_ in targets(dd).items()}
            q, res = solve_tips(ctx, side, g, q, T, lo_b, hi_b, steep=steep, iters=iters)
            for f_ in list(res):
                if res[f_] > 1.5 and steep is not None:
                    q2, r2 = solve_tips(ctx, side, g, q, {f_: T[f_]}, lo_b, hi_b, steep=None, iters=iters)
                    if r2[f_] < res[f_] - 0.3 and _elev_deg(ctx, side, q2, g, f_) >= steep_min:
                        q, res = q2, dict(res, **r2)
            lowz = digit_low(q, g.R, g.p)
            need = {f_: tip_clear - lowz[f_] for f_ in digits}          # raise (> 0) to clear the support
            if contact_h is not None and pts_near is not None:
                for f_ in digits:
                    cols = digit_colliders(ctx, side, q, g.R, g.p, f_)
                    x_, p_ = first_contact(cols, pts_near, dirs[f_])
                    if p_ is not None:
                        want = (contact_h - (float(p_[2]) - z_s))         # move the contact to contact_h
                        need[f_] = max(need[f_], want)                    # never below the support clearance
                        cinfo[f_] = round(1e3 * (float(p_[2]) - z_s), 2)
            else:
                need = {f_: max(0.0, v_) for f_, v_ in need.items()}
            if max(abs(v_) for v_ in need.values()) < 0.0002:
                break
            for f_ in digits:
                dz[f_] += need[f_]
        return q, res, dz

    good_list = []
    for cd in cands[:int(tune.get("low_n_frames", 8))]:
        if not cd["ok"]:
            break
        g = Pose(cd["p"], cd["R"])
        cinfo.clear()
        q_start = {k_: float(np.clip(v_, lo_b.get(k_, -9), hi_b.get(k_, 9))) for k_, v_ in q_c0.items()}
        q_c, res_c, dz_c = solve_level(g, q_start, d_cont, st, contact_h=contact_h)
        ch_c = dict(cinfo)
        shift_mm = 0.0
        if max(res_c.values()) > 1.5 and tune.get("low_shift", True):
            # a digit that cannot reach its contact target: the hand moves along the pinch line toward it by the
            # missing distance (the other digit then reaches less far; the closure is contact-gated)
            tips_now = tip_sites_at(ctx, side, q_c, g.R, g.p, digits)
            T_ = targets(d_cont)
            miss = [float((T_[f_] - tips_now[f_]) @ ut) for f_ in digits if res_c[f_] > 1.5]
            dsh = float(np.clip(np.mean(miss), -0.008, 0.008))
            g2 = Pose(np.asarray(cd["p"], float) + ut * dsh, cd["R"])
            cinfo.clear()
            q2, r2, dz2 = solve_level(g2, q_c, d_cont, st, contact_h=contact_h)
            if max(r2.values()) < max(res_c.values()):
                g, q_c, res_c, dz_c, ch_c, shift_mm = g2, q2, r2, dz2, dict(cinfo), 1e3 * dsh
                cd = dict(cd, p=np.asarray(g2.p, float))
        cinfo.clear()
        q_o, res_o, dz_o = solve_level(g, q_c, d_open, st, contact_h=contact_h)
        ch_o = dict(cinfo)
        elev = {f_: round(_elev_deg(ctx, side, q_c, g, f_), 1) for f_ in digits}
        zt_c, zo_c, w_c = _low_points(ctx, side, q_c, cd["R"], cd["p"], z_s)
        zt_o, zo_o, w_o = _low_points(ctx, side, q_o, cd["R"], cd["p"], z_s)
        tips_o = tip_sites_at(ctx, side, q_o, cd["R"], cd["p"], digits)
        dmin_o = min(float(np.min(np.linalg.norm(pts_xy - tips_o[f_][:2], axis=1))) - rt[f_] for f_ in digits)
        thumb_ok, thumb_issues = (True, [])
        try:
            thumb_ok, thumb_issues = sh0.thumb_ok(q_c)
        except Exception:
            pass
        rec = {"beta": cd["beta"], "gamma": cd["gamma"], "ik_mm": cd["ik_mm"], "ik_deg": cd["ik_deg"],
               "res_c": res_c, "res_o": res_o, "elev": elev, "z_tip_mm": [round(1e3 * zt_c, 1), round(1e3 * zt_o, 1)],
               "z_other_mm": [round(1e3 * zo_c, 1), round(1e3 * zo_o, 1)], "worst": [w_c, w_o],
               "open_clear_mm": round(1e3 * dmin_o, 1), "thumb_ok": bool(thumb_ok),
               "thumb_issues": [str(x)[:60] for x in (thumb_issues or [])][:3],
               "dz_mm": {f_: [round(1e3 * dz_c[f_], 1), round(1e3 * dz_o[f_], 1)] for f_ in digits},
               "contact_h_mm": [None if contact_h is None else round(1e3 * contact_h, 2), ch_c, ch_o],
               "shift_mm": round(shift_mm, 1)}
        tried.append(rec)
        good = (max(res_c.values()) <= float(tune["low_res_mm"])
                and min(zo_c, zo_o) >= float(tune["low_clear_m"]) and min(zt_c, zt_o) >= float(tune["low_tip_clear_m"])
                and dmin_o >= float(tune["low_open_clear_m"]) and min(elev.values()) >= steep_min - 5.0)
        if not good:
            continue
        # contact-height error: how far above the wanted height the digits first touch (round sections squeezed from
        # above roll out of the pinch in the lift)
        ch_err = max(((ch_c.get(f_, 0.0) * 1e-3) - contact_h) for f_ in digits) if (contact_h is not None and ch_c) else 0.0
        rec["ch_err_mm"] = round(1e3 * ch_err, 2)
        score = (0 if thumb_ok else 1, max(0.0, ch_err - float(tune.get("low_ch_tol", 0.0015))) * 1e3 // 1.0, cd["cost"])
        good_list.append((score, cd, g, q_c, q_o, rec))
    if good_list:
        good_list.sort(key=lambda x: x[0])
        _, cd, g, q_c, q_o, rec = good_list[0]
        rec["chosen"] = True
        # the sweep table: straight lines at the contact height, open -> contact, plus the squeeze
        tab = [(0.0, q_o)]
        q_prev = q_o
        for s_ in (0.25, 0.5, 0.75):
            dd = {f: d_open[f] + s_ * (d_cont[f] - d_open[f]) for f in digits}
            q_s, _, _ = solve_level(g, q_prev, dd, st, iters=20, contact_h=contact_h)
            tab.append((s_, q_s))
            q_prev = q_s
        tab.append((1.0, q_c))
        q_sq, _, _ = solve_level(g, q_c, d_sq, st, iters=20, contact_h=contact_h)
        keys = list(sh0.q_pre)
        full = lambda q: {k_: float(q.get(k_, sh0.q_closed.get(k_, 0.0))) for k_ in keys}
        opts = dict(sh0.options)
        opts["_table"] = [(a_, full(q_)) for a_, q_ in tab]
        opts["sweep"] = {"z_e": z_e, "h_eq": h_eq}
        appr = np.asarray(cd["R"], float).T @ np.array([0.0, 0.0, -1.0])
        shape = dataclasses.replace(sh0, q_open=full(q_o), q_pre=full(q_o), q_closed=full(q_c), q_squeezed=full(q_sq),
                                    options=opts, approach_dir_local=appr)
        Rw_, pw_ = np.asarray(cd["R"], float), np.asarray(cd["p"], float)
        tips_h = []
        for a_, q_ in tab:
            tw = tip_sites_at(ctx, side, full(q_), Rw_, pw_, digits)
            tips_h.append((a_, {f_: Rw_.T @ (tw[f_] - pw_) for f_ in digits}))
        ctx.kin.set_commanded(ctx.cmd.targets)
        return {"shape": shape, "p": np.asarray(cd["p"], float), "R": np.asarray(cd["R"], float), "z_e": z_e, "c": c,
                "tips_h": tips_h,
                "digits": tuple(digits), "gtype": gt, "az": az, "r": r,
                "diag": {"site": site.info, "z_e_mm": round(1e3 * z_e, 2), "frame": rec, "tried": tried,
                         "n_ok": sum(1 for x in cands if x["ok"]),
                         "ik_best": [(x["beta"], x["gamma"], x["ik_mm"]) for x in cands[:3]]}}
    ctx.kin.set_commanded(ctx.cmd.targets)
    return {"fail": True, "diag": {"site": site.info, "tried": tried, "n_ok": sum(1 for x in cands if x["ok"]),
                                   "ik_best": [(x["beta"], x["gamma"], x["ik_mm"], x["ik_deg"]) for x in cands[:3]]}}


def plan_low(ctx, obj: dict, name: str, side: str, tune: dict) -> dict:
    o = ctx.scene.obj(name)
    z_s = float(ctx.scene.support_z(np.asarray(o.pos, float)[:2]))
    try:
        sh_xy = np.asarray(ctx.hands[side].shoulder, float)[:2]
    except Exception:
        sh_xy = _shoulder_xy(ctx.info, side)
    nd = int(tune.get("low_digits", 2))
    digits = ("thumb", "index") if nd == 2 else ("thumb", "index", "middle")
    sites = low_sites(obj, o.pos, o.R, z_s, sh_xy, k=int(tune["low_n_sites"]))
    if not sites:
        raise RuntimeError(f"precision(low): no pinch site on {name}")
    fails = []
    for site in sites:
        fr = low_frame(ctx, side, site, name, obj, tune, digits=digits, steep_deg=float(tune.get("low_steep_deg", 60.0)),
                       steep_min=float(tune.get("low_steep_min", 20.0)))
        if fr is not None and not fr.get("fail"):
            fr["site"] = site
            fr["fails"] = fails
            return fr
        fails.append(fr["diag"] if fr else {"site": site.info})
    raise RuntimeError(f"precision(low): no reachable sweep pinch on {name}: "
                       + "; ".join(f"{f['site'].get('part')} th{f['site'].get('theta_deg')} dev{f['site'].get('thumb_dev_deg')}"
                                   f" n_ok {f.get('n_ok')} ik {f.get('ik_best')}" for f in fails)[:900])


def contact_opposition(ctx, side: str, name: str, digits, touch_N: float = 0.3, cone_deg: float = 35.0,
                       other_max_N: float = 1.0, line_deg: float = 55.0, tilt_max_deg: float = 40.0):
    """(ok, info) for a pinch of a free object by `digits`, from the contact normals (obs: the normal points from
    entity a to b): every digit's distal link presses >= touch_N; the force-weighted normals of the digits oppose
    within cone_deg (2 digits: n_a . n_b <= -cos; more: the thumb's against the fingers' mean), and the line between
    the thumb's and the fingers' contact centres lies within cone_deg of the thumb's normal (a squeeze, not a shear);
    no other hand link presses more than other_max_N (line_deg: the contacts on a long object may sit a few mm
    apart along it: the pads touch behind the fingertip ends; pen: 6 mm at a 10 mm grip, 36 deg). Unlike an azimuth test about one point it holds for a pinch
    across a long object anywhere along it (CHOSEN cone: inside the skin's friction cone, atan(1.0) = 45 deg)."""
    from hoigenbench.skills import _b2util as U
    S = U.SIDE_LINK[side]
    tips = {f"{S}Hand{U.TIP_LINKS[f]}": f for f in digits}
    F = {f: 0.0 for f in digits}
    nsum = {f: np.zeros(3) for f in digits}
    psum = {f: np.zeros(3) for f in digits}
    others = {}
    for c in ctx.obs["contacts"]:
        a, b, f_ = c["a"], c["b"], float(c["force"])
        if b == name and a.startswith(S + "Hand"):
            hand, sgn = a, 1.0
        elif a == name and b.startswith(S + "Hand"):
            hand, sgn = b, -1.0
        else:
            continue
        d = tips.get(hand.split("_")[0])
        if d is None:
            others[hand] = others.get(hand, 0.0) + f_
            continue
        F[d] += f_
        nsum[d] += f_ * sgn * np.asarray(c.get("normal", (0, 0, 0)), float)      # hand -> object
        psum[d] += f_ * np.asarray(c["point"], float)
    missing = [d for d in digits if F[d] < touch_N]
    oth = [k for k, v in others.items() if v >= other_max_N]
    info = {"forces": {d: round(F[d], 3) for d in digits}, "missing": missing, "others": oth}
    if missing or oth:
        return False, info
    n = {d: U.unit(nsum[d]) for d in digits}
    p = {d: psum[d] / F[d] for d in digits}
    fing = [d for d in digits if d != "thumb"]
    n_f = U.unit(np.sum([n[d] * F[d] for d in fing], axis=0))
    p_f = np.sum([p[d] * F[d] for d in fing], axis=0) / sum(F[d] for d in fing)
    c_ = math.cos(math.radians(cone_deg))
    opp = float(n["thumb"] @ n_f)
    line = U.unit(p_f - p["thumb"])
    along = float(line @ n["thumb"])
    # a pinch of a thin or low object from above presses on its upper edges: both normals tilted down by delta,
    # n . n = -cos(2 delta), which the 3D test rejects for delta > cone / 2 although the grip holds while delta is
    # inside the friction cone (the spoon's 3 mm handle: delta ~28 deg, the straw: 25 deg). Second test: the
    # HORIZONTAL normals opposed within cone_deg and each normal within tilt_max_deg of the horizontal (CHOSEN 40:
    # inside atan(1.0) = 45 deg, the skin's friction at 1-20 N)
    hz = lambda v: U.unit(np.array([v[0], v[1], 0.0]))
    opp_h = float(hz(n["thumb"]) @ hz(n_f))
    tilt = max(abs(math.degrees(math.asin(float(np.clip(n[d][2], -1, 1))))) for d in digits)
    info.update({"n_dot": round(opp, 3), "line_dot": round(along, 3), "n_dot_h": round(opp_h, 3), "tilt": round(tilt, 1)})
    ok3 = opp <= -c_
    okh = opp_h <= -c_ and tilt <= tilt_max_deg
    return bool((ok3 or okh) and along >= math.cos(math.radians(line_deg))), info


# ---- 3. the sweep pinch skill -------------------------------------------------------------------------------------
class _Lazy:
    cls = None


def sweep_pinch_class():
    if _Lazy.cls is not None:
        return _Lazy.cls
    from hoigenbench.skills import _b2util as U
    from hoigenbench.skills.context import Skill, Status
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.pinch import sync_driver

    class SweepPinch(Skill):
        """See the module docstring, step 3. wrist_at(ctx, standoff, shift, frozen) -> kin.Pose of the hand link at the
        contact pose raised by `standoff` (m, vertical) and shifted by `shift` (world), following the object's live
        position and heading (frozen: the pose captured at the start of the sweep)."""
        name = "sweep_pinch"

        def __init__(self, side, obj, shape, wrist_at, digits, ut_fn, *, z_e: float, tip_names: dict,
                     seek_mm_s: float = 40.0, over: float = 0.006, touch_N: float = 0.15, F_tip_N: float = 1.0,
                     close_s: float = 0.7, a_max: float = 1.25, hold_s: float = 0.15, timeout_s: float = 9.0,
                     table_touch_N: float = 0.1, table_hi_N: float = 0.8, max_corr: int = 2, corr_up: float = 0.010,
                     corr_shift: float = 0.003, k_force: float = 0.6, ik_kw: dict | None = None, state_fn=None,
                     stiff_arm: float = 1.0, effort: float = 0.3, z_servo: bool = True, unpress: bool = False,
                     z_band=(-0.008, 0.010), z_tip_target: float = 0.0003, k_home: float = 2.5,
                     off_max: float = 0.030, ff_sag: bool = True, c_of=None, tips_h=None, home_tips: bool = True,
                     k_rot: float = 2.0, rot_max_deg: float = 12.0, moved_max: float = 0.015, p_obj_plan=None):
            self.side, self.obj, self.shape, self.wrist_at, self.digits, self.ut_fn = side, obj, shape, wrist_at, tuple(digits), ut_fn
            self.z_e, self.tip_names = float(z_e), dict(tip_names)
            self.z_tip_target = float(z_tip_target)
            self.k_home, self.off_max, self.ff_sag = float(k_home), float(off_max), bool(ff_sag)
            self.c_of = c_of
            self.tips_h, self.home_tips = tips_h, bool(home_tips)
            self.moved_max, self.p_obj_plan = float(moved_max), p_obj_plan
            self.k_rot, self.rot_max = float(k_rot), math.radians(rot_max_deg)
            self.seek_v, self.over, self.touch_N, self.F_tip_N = seek_mm_s * 1e-3, over, touch_N, F_tip_N
            self.close_s, self.a_max, self.hold_s, self.timeout_s = close_s, a_max, hold_s, timeout_s
            self.table_touch_N, self.table_hi_N, self.max_corr = table_touch_N, table_hi_N, max_corr
            self.corr_up, self.corr_shift, self.k_force = corr_up, corr_shift, k_force
            self.ik_kw = dict(ik_kw or {})
            self.state_fn, self.stiff_arm, self.effort, self.z_servo, self.unpress = state_fn, stiff_arm, effort, z_servo, unpress
            self.z_band = z_band
            self.claims = (f"{side}_arm", f"{side}_hand")

        # -- helpers --
        def _forces(self, ctx):
            S = U.SIDE_LINK[self.side]
            obj_links, tab = {}, 0.0
            for c in ctx.obs["contacts"]:
                a, b, F = c["a"], c["b"], float(c["force"])
                for x, y in ((a, b), (b, a)):
                    if not x.startswith(S + "Hand"):
                        continue
                    if y == self.obj:
                        obj_links[x] = obj_links.get(x, 0.0) + F
                    elif y == "table":
                        tab += F
            return obj_links, tab

        def _digit_of(self, link):
            base = link.split("_")[0]
            for f, nm in self.tip_names.items():
                if base == nm:
                    return f
            return None

        def _planned_mid(self, g):
            """Where the plan puts the fingertip ENDs' midpoint with the hand at g and the digits at self.af."""
            if not self.tips_h:
                return None
            grid = [a_ for a_, _ in self.tips_h]
            pts = []
            for f in self.digits:
                a = float(np.clip(self.af.get(f, 0.0), grid[0], grid[-1]))
                v = np.array([np.interp(a, grid, [tt[f][i] for _, tt in self.tips_h]) for i in range(3)])
                pts.append(np.asarray(g.p, float) + np.asarray(g.R, float) @ v)
            return np.mean(pts, axis=0)

        def _measured_mid(self, ctx):
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            S_ = U.SIDE_LINK[self.side]
            nm_ = {"thumb": "Thumb", "index": "Index", "middle": "Middle"}
            m_ = np.mean([np.asarray(kin.site(f"{S_}Hand{nm_[f]}End"), float) for f in self.digits], axis=0)
            kin.set_commanded(ctx.cmd.targets)
            return m_

        def _cmd(self, ctx, s, k_lat: float = 0.0, k_z: float = 0.0, k_rot: float = 0.0):
            """Arm to the contact pose raised by s, plus the homing offsets: an integral of the error of the measured
            fingertip midpoint from where the plan puts it (else of the hand's position; the arm sits 5-15 mm and a
            few degrees off its command at this reach, and the fingertips 7 mm off along the pinch line),
            lateral gain k_lat and vertical k_z (1 / s), clipped to off_max; and of the hand's orientation error
            (k_rot, clipped to rot_max)."""
            g = self.wrist_at(ctx, s, self.shift, self.frozen)
            if k_lat > 0 or k_z > 0:
                pm = self._planned_mid(g) if self.home_tips else None
                if pm is not None:
                    e = pm - self._measured_mid(ctx)
                else:
                    p_h, _ = U.hand_pose(ctx, self.side)
                    e = np.asarray(g.p, float) - np.asarray(p_h, float)
                self.off = U.clip_norm(self.off + ctx.dt * np.array([k_lat * e[0], k_lat * e[1], k_z * e[2]]), self.off_max)
            if k_rot > 0:
                _, R_m = U.hand_pose(ctx, self.side)
                R_c = U.ex(self.off_r) @ np.asarray(g.R, float)
                e_r = U.rv(np.asarray(g.R, float) @ np.asarray(R_m, float).T)
                self.off_r = U.clip_norm(self.off_r + ctx.dt * k_rot * e_r, self.rot_max)
            p_c = np.asarray(g.p, float) + self.off
            R_c = U.ex(self.off_r) @ np.asarray(g.R, float)
            sol = U.solve_arm(ctx, self.side, p_c, R_c, **self.ik_kw)
            U.apply_targets(ctx, sol.targets)
            sync_driver(ctx, self.side, p_c, R_c, sol)
            self.last_ik_mm = round(1e3 * float(sol.pos_err_m), 1)
            return g

        def _hand(self, ctx, af):
            U.apply_targets(ctx, U.hand_targets_per_finger(self.shape, af))
            U.set_efforts(ctx, self.shape.channels, self.effort)
            U.set_efforts(ctx, self.shape.idle, 0.1)

        def _tip_z(self, ctx):
            """Lowest point of the digits' distal colliders (capsule + pad) above the support, from the measured pose."""
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            m, d = kin.m, kin.d
            if getattr(self, "_tipg", None) is None:
                S = U.SIDE_LINK[self.side]
                names = {self.tip_names[f] for f in self.digits}
                self._tipg = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.split("_")[0] in names
                              and (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))]
                inv = {v_: k_ for k_, v_ in self.tip_names.items()}
                self._geom_digit = {g: inv.get(m.body(int(m.geom_bodyid[g])).name.split("_")[0]) for g in self._tipg}
            # the fingertip ENDs in the live site frame (mm: along the pinch line toward the thumb, across, height)
            ut = self.ut_fn(ctx)
            un = np.array([-ut[1], ut[0], 0.0])
            g0_ = self.wrist_at(ctx, 0.0, np.zeros(3), self.frozen)
            c_ = self.c_of(ctx) if hasattr(self, "c_of") and self.c_of is not None else None
            if c_ is not None:
                S_ = U.SIDE_LINK[self.side]
                nm_ = {"thumb": "Thumb", "index": "Index", "middle": "Middle"}
                self.tips_mm = {f: [round(1e3 * float((kin.site(f"{S_}Hand{nm_[f]}End") - c_) @ v), 1) for v in (ut, un)]
                                + [round(1e3 * float(kin.site(f"{S_}Hand{nm_[f]}End")[2] - self.z_sup), 1)] for f in self.digits}
            zd = {}
            for g in self._tipg:
                c = d.geom_xpos[g]
                Rn = d.geom_xmat[g].reshape(3, 3)
                t_, sz = int(m.geom_type[g]), m.geom_size[g]
                if t_ == 3:
                    a = Rn[:, 2] * sz[1]
                    z = min(c[2] + a[2], c[2] - a[2]) - sz[0]
                elif t_ == 2:
                    z = c[2] - sz[0]
                else:
                    z = c[2] - float(m.geom_rbound[g])
                dg_ = self._geom_digit.get(g)
                zd[dg_] = min(zd.get(dg_, 1.0), float(z))
            self.zd_mm = {k_: round(1e3 * (v_ - self.z_sup), 1) for k_, v_ in zd.items()}
            # the HIGHEST digit's lowest point: every digit must come down to the support (a hand rolled a few degrees
            # left the thumb 2+ mm up and it passed over a 2.2 mm key while the index grazed the table)
            zmin = max(zd.values()) if zd else 1.0
            kin.set_commanded(ctx.cmd.targets)
            return zmin - self.z_sup

        def _seek_from(self, ctx, s_start):
            self.track = U.ScalarTrack(s_start)
            T = max((s_start + self.over) / max(self.seek_v, 1e-3), 0.3)
            self.track.add(ctx.t, T, -self.over)

        # -- lifecycle --
        def start(self, ctx):
            U.claim_arm(ctx, self.side, self)
            self.frozen = None
            self.shift = np.zeros(3)
            g0 = self.wrist_at(ctx, 0.0, self.shift, None)
            ctx.kin.set_commanded(ctx.cmd.targets)
            p_cmd = np.asarray(ctx.kin.wrist(self.side).p, float)
            self.z_sup = float(ctx.scene.support_z(np.asarray(ctx.scene.obj(self.obj).pos, float)[:2]))
            # the arm's static offset at the end of the reach (commanded wrist - measured hand): the homing starts there,
            # and the descent from where the hand IS
            p_h0, _ = U.hand_pose(ctx, self.side)
            s0 = max(0.0, float((np.asarray(p_h0, float) - g0.p)[2]))
            self.off = U.clip_norm(p_cmd - np.asarray(p_h0, float), self.off_max) if self.ff_sag else np.zeros(3)
            self.off_r = np.zeros(3)
            self._seek_from(ctx, s0)
            self.phase, self.n_corr, self.t0 = "seek", 0, ctx.t
            self.af = {f: 0.0 for f in self.digits}
            self.a_touch, self.a_hold = {}, {}
            self.t_ok = None
            self.s_frz = None
            self.t_sweep = None
            self.p_obj0 = (np.asarray(self.p_obj_plan, float).copy() if self.p_obj_plan is not None
                           else np.asarray(ctx.scene.obj(self.obj).pos, float).copy())
            ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)
            ctx.mark(skill=self.name, event="start", s0_mm=round(1e3 * s0, 1))

        def _to_sweep(self, ctx, s, why):
            import copy as _copy
            o = ctx.scene.obj(self.obj)
            self.frozen = (np.asarray(o.pos, float).copy(), heading(o.R))
            self.s_frz = float(s)
            self.s_sweep0 = float(s)
            self.phase = "sweep"
            self.t_sweep = ctx.t
            ctx.blackboard[f"q_contact_{self.obj}"] = ctx.hands[self.side].measured(ctx.obs)
            ctx.mark(skill=self.name, event="sweep", why=why, s_mm=round(1e3 * s, 1), n_corr=self.n_corr,
                     shift_mm=[round(1e3 * float(v), 1) for v in self.shift[:2]],
                     obj_moved_mm=round(1e3 * float(np.linalg.norm(np.asarray(o.pos, float)[:2] - self.p_obj0[:2])), 1))

        def step(self, ctx):
            t = ctx.t
            obj_links, F_tab = self._forces(ctx)
            tips = {f: 0.0 for f in self.digits}
            for lk, F in obj_links.items():
                f = self._digit_of(lk)
                if f in tips:
                    tips[f] += F
            if t - self.t0 > self.timeout_s:
                ctx.mark(skill=self.name, event="timeout", phase=self.phase, tips=tips, af=dict(self.af))
                return Status.FAILED
            if t - getattr(self, "t_diag", -1.0) >= 0.1:
                self.t_diag = t
                p_h, _ = U.hand_pose(ctx, self.side)
                g_ = self.wrist_at(ctx, 0.0, self.shift, self.frozen)
                ctx.mark(skill=self.name, event="diag", phase=self.phase, d_mm=[round(1e3 * float(v), 1) for v in (p_h - g_.p)],
                         s_cmd_mm=round(1e3 * float(self.s_frz if self.phase == "sweep" else self.track.at(t)), 1),
                         ik_mm=getattr(self, "last_ik_mm", None), F_tab=round(F_tab, 3), tips={k: round(v, 2) for k, v in tips.items()},
                         zt_mm=round(1e3 * self._tip_z(ctx), 1), af={k: round(v, 2) for k, v in self.af.items()},
                         off_mm=[round(1e3 * float(v), 1) for v in self.off], ends=getattr(self, "tips_mm", None),
                         off_r_deg=round(math.degrees(float(np.linalg.norm(self.off_r))), 1),
                         state=str(getattr(self, "last_state", None))[:200], zd=getattr(self, "zd_mm", None))
            if self.phase in ("seek", "correct"):
                moved = float(np.linalg.norm(np.asarray(ctx.scene.obj(self.obj).pos, float)[:2] - self.p_obj0[:2]))
                if moved > self.moved_max:
                    ctx.mark(skill=self.name, event="disturbed", moved_mm=round(1e3 * moved, 1), phase=self.phase)
                    return Status.FAILED
            if self.phase == "seek":
                s = self.track.at(t)
                p_h, _ = U.hand_pose(ctx, self.side)
                g = self.wrist_at(ctx, 0.0, self.shift, None)
                s_meas = float(p_h[2] - g.p[2])
                lat = float(np.linalg.norm((p_h - g.p)[:2]))
                touched = {lk: F for lk, F in obj_links.items() if F >= self.touch_N}
                if touched:
                    if self.n_corr < self.max_corr:
                        ut = self.ut_fn(ctx)
                        dsh = np.zeros(3)
                        for lk in touched:
                            f = self._digit_of(lk)
                            if f == "thumb":
                                dsh += ut * self.corr_shift
                            elif f is not None:
                                dsh -= ut * self.corr_shift
                        self.shift = U.clip_norm(self.shift + dsh, 0.008)
                        self.n_corr += 1
                        self.phase = "correct"
                        self.track = U.ScalarTrack(max(s, s_meas))
                        self.t_corr_end = self.track.add(t, 0.3, max(s, s_meas) + self.corr_up)
                        ctx.mark(skill=self.name, event="correct", links={k: round(v, 2) for k, v in touched.items()},
                                 shift_mm=[round(1e3 * float(v), 1) for v in self.shift[:2]], s_meas_mm=round(1e3 * s_meas, 1))
                    else:
                        self._to_sweep(ctx, max(s, s_meas), "touch")
                elif F_tab >= self.table_touch_N:
                    self._to_sweep(ctx, max(s, s_meas) + 0.0005, "table")
                elif s_meas <= 0.001 and lat <= 0.008:
                    self._to_sweep(ctx, s, "arrived")
                elif t > self.track.t_end + 0.8:
                    self._to_sweep(ctx, s, "track_end")
                if self.phase in ("seek", "correct"):
                    self._cmd(ctx, self.track.at(t), self.k_home, self.k_home, self.k_rot)
                    self._hand(ctx, self.af)
                    return Status.RUNNING
            if self.phase == "correct":
                self._cmd(ctx, self.track.at(t), self.k_home, self.k_home, self.k_rot)
                self._hand(ctx, self.af)
                if t >= self.t_corr_end:
                    self.phase = "seek"
                    self._seek_from(ctx, self.track.at(t))
                return Status.RUNNING
            # ---- sweep / squeeze ----
            dt = ctx.dt
            if self.z_servo:
                zt = self._tip_z(ctx)
                if F_tab > self.table_hi_N:
                    self.s_frz += 0.015 * dt
                elif F_tab < 0.6 * self.table_hi_N and zt > self.z_tip_target + 0.0008:
                    self.s_frz -= 0.012 * dt
                self.s_frz = float(np.clip(self.s_frz, self.s_sweep0 + self.z_band[0], self.s_sweep0 + self.z_band[1]))
            self._cmd(ctx, self.s_frz, self.k_home if not self.a_touch else 0.0, 0.0, self.k_rot if not self.a_touch else 0.0)
            rate = 1.0 / max(self.close_s, 0.1)
            for f in self.digits:
                F = tips.get(f, 0.0)
                if F >= self.touch_N:
                    if f not in self.a_touch:
                        self.a_touch[f] = self.af[f]
                        self.a_hold[f] = self.af[f] + 0.03
                        ctx.mark(skill=self.name, event="touch", digit=f, a=round(self.af[f], 3), F=round(F, 3),
                                 t_sweep=round(t - self.t_sweep, 3))
                    elif len(self.a_touch) == len(self.digits):
                        stp = self.k_force * dt * math.log(self.F_tip_N / max(F, 0.05))
                        self.a_hold[f] = float(np.clip(self.a_hold[f] + stp, self.a_touch[f] - 0.3, self.a_touch[f] + 0.6))
                elif f in self.a_touch:
                    self.a_hold[f] = min(self.a_touch[f] + 0.6, self.a_hold[f] + 0.4 * dt)
                if f in self.a_hold:
                    self.af[f] += float(np.clip(self.a_hold[f] - self.af[f], -rate * dt, rate * dt))
                else:
                    self.af[f] = min(self.a_max, self.af[f] + rate * dt)
            self._hand(ctx, self.af)
            missed = [f for f in self.digits if f not in self.a_touch and self.af[f] >= self.a_max - 1e-6]
            if missed:
                ctx.mark(skill=self.name, event="missed", digits=missed, tips=tips, af=dict(self.af))
                return Status.FAILED
            ok, inf = (self.state_fn(ctx, tips) if self.state_fn is not None else (False, {}))
            self.last_state = (ok, inf)
            if ok:
                ok = all(0.4 * self.F_tip_N <= tips.get(f, 0.0) <= 2.5 * self.F_tip_N for f in self.digits)
            if ok:
                self.t_ok = self.t_ok or t
                if t - self.t_ok >= self.hold_s:
                    bb = ctx.blackboard
                    bb[f"grasp_T_{self.obj}"] = U.grasp_transform(ctx, self.side, self.obj)
                    bb[f"grasp_Tc_{self.obj}"] = U.grasp_transform_cmd(ctx, self.side, self.obj)
                    bb[f"pinch_af_{self.obj}"] = dict(self.af)
                    bb[f"pinch_a_{self.obj}"] = float(max(self.af.values()))
                    bb[f"pinch_shape_{self.obj}"] = self.shape
                    bb[f"grasp_shape_{self.obj}"] = self.shape
                    bb.pop(f"pinch_grip_{self.obj}", None)
                    o = ctx.scene.obj(self.obj)
                    ctx.mark(skill=self.name, event="done", tips={k: round(v, 3) for k, v in tips.items()},
                             af={k: round(v, 3) for k, v in self.af.items()}, F_table=round(F_tab, 3),
                             obj_moved_mm=round(1e3 * float(np.linalg.norm(np.asarray(o.pos, float)[:2] - self.p_obj0[:2])), 1),
                             t_sweep=round(t - self.t_sweep, 3))
                    if self.unpress:
                        p_m, R_m = U.hand_pose(ctx, self.side)
                        sol = U.solve_arm(ctx, self.side, p_m, R_m, **self.ik_kw)
                        U.apply_targets(ctx, sol.targets)
                        sync_driver(ctx, self.side, p_m, R_m, sol)
                    return Status.DONE
            else:
                self.t_ok = None
            return Status.RUNNING

    _Lazy.cls = SweepPinch
    return SweepPinch


def _hold_skill(S, name, sh, gk, tune):
    from hoigenbench.skills.pinch import PinchHold
    if tune.get("light_grip"):
        _, LightHold = light_hold_class()
        lk = {"sm": float(tune.get("light_sm", 5.0)), "F_min": float(tune.get("light_F_min", 0.25)),
              "t_hold": float(tune.get("light_t_hold", 1.0)), "tau_relax": float(tune.get("light_tau", 0.8)),
              "F_start": float(tune.get("light_F_start", 1.0))}
        gk2 = dict(gk, stiff_hand=float(tune.get("light_stiff_hand", gk.get("stiff_hand", 0.8))),
                   dead=float(tune.get("light_dead", 0.25)))
        gk2.pop("F_floor", None)
        return LightHold(S, name, sh, light_kw=lk, F_floor=lk["F_min"], **{k: v for k, v in gk2.items()})
    return PinchHold(S, name, sh, grip_mode="depth", **gk)


def cmd_hand_clearance(ctx, side: str, z_sup: float) -> float:
    """Lowest point of the hand's colliders (palm, digits, pads) above the support in the COMMANDED posture (the private
    model at ctx.cmd.targets): what the transport's table keep-out (fingers 3 mm) will see."""
    kin = ctx.kin
    kin.set_commanded(ctx.cmd.targets)
    m, d = kin.m, kin.d
    zmin = 1.0
    for g in _hand_geoms(kin, side):
        c = d.geom_xpos[g]
        Rn = d.geom_xmat[g].reshape(3, 3)
        t_, sz = int(m.geom_type[g]), m.geom_size[g]
        if t_ == 3:
            a = Rn[:, 2] * sz[1]
            z = min(c[2] + a[2], c[2] - a[2]) - sz[0]
        elif t_ == 2:
            z = c[2] - sz[0]
        elif t_ == 6:
            z = c[2] - float(np.abs(Rn[2, :]) @ sz[:3])
        else:
            z = c[2] - float(m.geom_rbound[g])
        zmin = min(zmin, float(z))
    return zmin - z_sup


def liftoff_class():
    from hoigenbench.skills import _b2util as U
    from hoigenbench.skills.context import Skill, Status
    from hoigenbench.skills.pinch import sync_driver
    from hoigenbench.skills.reach import ArmDriver

    class LiftOff(Skill):
        """The first centimetre or two of the pick-up, done by the family: the arm command (which sits ~15 mm under the
        hand at this reach: the arm's sag, homed out during the sweep) rises along a minimum-jerk ramp until the
        commanded hand clears the support by `clear_m`, with the grip held by the hold step. Without it the bench's
        transport (its per-tick IK keeps the commanded fingers 3 mm over the table) snapped the command up 17 mm in
        one tick and the hand jerked out of the pinch (command 847.9 -> 864.7 mm in one tick, the pen
        dropped). DONE at the end of the ramp."""
        name = "liftoff"

        def __init__(self, side, obj, *, clear_m: float = 0.004, v: float = 0.05, T_min: float = 0.3, ik_kw=None,
                     dz_max: float = 0.035):
            self.side, self.obj, self.clear_m, self.v, self.T_min = side, obj, clear_m, v, T_min
            self.ik_kw, self.dz_max = dict(ik_kw or {}), dz_max
            self.claims = (f"{side}_arm",)

        def start(self, ctx):
            U.claim_arm(ctx, self.side, self)
            drv = ArmDriver.of(ctx, self.side)
            p_w, R_w = drv.commanded_wrist(ctx)
            self.p0, self.R0 = np.asarray(p_w, float), np.asarray(R_w, float)
            z_sup = float(ctx.scene.support_z(np.asarray(ctx.scene.obj(self.obj).pos, float)[:2]))
            cl = cmd_hand_clearance(ctx, self.side, z_sup)
            self.dz = float(np.clip(self.clear_m - cl, 0.0, self.dz_max))
            self.T = max(self.T_min, 1.875 * self.dz / max(self.v, 1e-3))
            self.t0 = ctx.t
            ctx.kin.set_commanded(ctx.cmd.targets)
            ctx.mark(skill=self.name, event="start", cmd_clear_mm=round(1e3 * cl, 1), dz_mm=round(1e3 * self.dz, 1),
                     T=round(self.T, 2))

        def step(self, ctx):
            u = U.minjerk((ctx.t - self.t0) / self.T)
            p = self.p0 + np.array([0.0, 0.0, u * self.dz])
            sol = U.solve_arm(ctx, self.side, p, self.R0, **self.ik_kw)
            U.apply_targets(ctx, sol.targets)
            sync_driver(ctx, self.side, p, self.R0, sol)
            if ctx.t - self.t0 >= self.T:
                o = ctx.scene.obj(self.obj)
                ctx.mark(skill=self.name, event="done", obj_z_mm=round(1e3 * (float(o.base[2]) - float(
                    ctx.scene.support_z(np.asarray(o.pos, float)[:2]))), 1))
                return Status.DONE
            return Status.RUNNING

    return LiftOff


# ---- the family entry -------------------------------------------------------------------------------------------
def grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict | None = None):
    tune = {**TUNE, **dict(tune or {})}
    if not (tune.get("low_mode", True) and is_low(obj)):
        gs = grasp_steps_v05(obj, name, side, ctx, tune)
        if tune.get("light_grip"):
            gk = dict(F_floor=float(tune["F_floor_N"]), stiff_hand=float(tune["stiff_hand"]), mu=float(tune["mu"]),
                      a_min=float(tune.get("grip_a_min", -1.0)))
            gk.update(tune.get("grip_kw") or {})
            sh = gs.shape
            for i, st in enumerate(gs.steps):
                if st.name == f"{side}_hold":
                    gs.steps[i] = dataclasses.replace(st, skill=_hold_skill(side, name, sh, gk, tune))
            gs.meta["light_grip"] = True
        return gs
    return low_grasp_steps(obj, name, side, ctx, tune)


def low_grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict):
    from hoigenbench.grasp import api
    from hoigenbench.skills.context import Command, GRIPS, STIFF, Status
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.pinch import PinchHold, PinchRelease
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.transport import Place

    S = side
    if getattr(ctx, "cmd", None) is None:
        info = ctx.info
        ctx.cmd = Command(np.asarray(info["init_targets"], float).copy(), np.ones(len(STIFF)), np.zeros(len(GRIPS)),
                          {n: i for i, n in enumerate(info["actuator_names"])})
    if getattr(ctx, "obs", None) is not None:
        ctx.scene.update(ctx.obs)
        try:
            ctx.kin.sync(ctx.obs["mj_qpos"])
        except Exception:
            pass
    pl = plan_low(ctx, obj, name, S, tune)
    sh, dg = pl["shape"], pl["digits"]
    ctx.blackboard[f"pinch_shape_{name}"] = sh
    ctx.blackboard[f"precision_plan_{name}"] = pl
    o0 = ctx.scene.obj(name)
    p_o0, yaw0 = np.asarray(o0.pos, float).copy(), heading(o0.R)
    p_w0, R_w0 = pl["p"], pl["R"]
    ut0 = np.asarray(pl["site"].thumb_dir_w, float)

    def wrist_at(cc, standoff, shift, frozen):
        if frozen is not None:
            po, yw = frozen
        else:
            o = cc.scene.obj(name)
            po, yw = np.asarray(o.pos, float), heading(o.R)
        Rz = rot_axis([0, 0, 1], yw - yaw0)
        p = np.array([po[0], po[1], p_o0[2]]) + Rz @ (p_w0 - p_o0) + np.array([0.0, 0.0, standoff]) + np.asarray(shift, float)
        return Pose(p, Rz @ R_w0)

    def ut_fn(cc):
        o = cc.scene.obj(name)
        return rot_axis([0, 0, 1], heading(o.R) - yaw0) @ ut0

    Sn = "Right" if S == "R" else "Left"
    tip_names = {f: f"{Sn}Hand{DISTAL[f]}" for f in dg}
    pre_up = float(tune["low_pre_up"])
    # the site frame for the opposition check: a vertical axis through the contact point, following the object
    site = pl["site"]
    vf = (lambda cc, s_=site, r_=pl["r"]: site_view(cc, name, s_, r_))
    SP = sweep_pinch_class()
    ik_kw = {"trunk": bool(tune.get("trunk", True)), "margin_deg": float(tune.get("ik_margin_deg", 3.0))}
    def c_of(cc):
        o = cc.scene.obj(name)
        Rz = rot_axis([0, 0, 1], heading(o.R) - yaw0)
        b = np.asarray(site.base_w, float)
        return np.array([o.pos[0], o.pos[1], p_o0[2]]) + Rz @ (b - p_o0)

    pinch = SP(S, name, sh, wrist_at, dg, ut_fn, z_e=pl["z_e"], tip_names=tip_names, c_of=c_of, tips_h=pl.get("tips_h"),
               p_obj_plan=p_o0, seek_mm_s=float(tune["low_seek_mm_s"]),
               home_tips=bool(tune.get("low_home_tips", True)), k_rot=float(tune.get("low_k_rot", 2.0)),
               touch_N=float(tune["low_touch_N"]),
               F_tip_N=float(tune["low_F_tip_N"]), close_s=float(tune["low_close_s"]),
               max_corr=int(tune["low_max_corr"]), ik_kw=ik_kw,
               state_fn=lambda cc, tips: contact_opposition(cc, S, name, dg, touch_N=0.3,
                                                            cone_deg=float(tune.get("low_cone_deg", 45.0)),
                                                            line_deg=float(tune.get("low_line_deg", 55.0))),
               stiff_arm=float(tune.get("low_stiff_arm", 1.0)), unpress=bool(tune.get("low_unpress", False)))

    gk = dict(F_floor=float(tune["F_floor_N"]), stiff_hand=float(tune["stiff_hand"]), mu=float(tune["mu"]),
              a_min=float(tune.get("grip_a_min", -1.0)))
    gk.update(tune.get("grip_kw") or {})
    size = 2 * pl["r"]
    reach_goal = lambda cc: wrist_at(cc, pre_up, np.zeros(3), None)
    steps = [
        Step(f"{S}_reach", Reach(S, goal=reach_goal, shape=sh, size=size, obj=name, other_arm_clear=0.005,
                                 stiff_arrive=1.0, trunk=bool(tune.get("trunk", True)), tilt_fail_deg=181.0,
                                 **dict(tune.get("low_reach_kw") or {}, **dict(tune.get("reach_kw") or {}))), lane=S),
        Step(f"{S}_pinch", pinch, lane=S, after=f"{S}_reach"),
        Step(f"{S}_hold", _hold_skill(S, name, sh, gk, tune), lane=f"{S}_hand", after=f"{S}_pinch",
             until=api.hold_until(name)),
    ]

    if tune.get("low_diag"):
        from hoigenbench.skills.context import Skill as _Sk

        class _Diag(_Sk):
            name = "n2_diag"
            claims = ()

            def start(self, cc):
                self.t0 = cc.t

            def step(self, cc):
                from hoigenbench.skills import _b2util as U_
                cc.kin.set_commanded(cc.cmd.targets)
                pc = np.asarray(cc.kin.wrist(S).p, float)
                ph, _ = U_.hand_pose(cc, S)
                tr = {k_: round(math.degrees(float(cc.cmd.targets[cc.cmd.index[k_]])), 1) for k_ in cc.cmd.index
                      if k_.startswith(f"{S}_thumb") or k_.startswith(f"{S}_index") or k_ in (f"{S}_wrist_flex", f"{S}_forearm_pron")}
                tr.update({"grip": [round(float(x), 2) for x in cc.cmd.grip[:3]],
                           "gd": (cc.blackboard.get(f"grip_diag_{name}") or {}).get("af"),
                           "Fg": round(float((cc.blackboard.get(f"grip_diag_{name}") or {}).get("F_goal", 0.0)), 3)})
                cc.mark(skill="n2_diag", cmd_mm=[round(1e3 * float(v), 1) for v in pc], hand_mm=[round(1e3 * float(v), 1) for v in ph],
                        stiff=[round(float(v), 2) for v in cc.cmd.stiffness], tr=tr)
                return Status.DONE if cc.t - self.t0 > float(tune.get("low_diag_s", 0.5)) else Status.RUNNING
        steps.append(Step(f"{S}_diag", _Diag(), lane=f"{S}_diag", after=str(tune.get("low_diag_after", f"{S}_pinch"))))

    class _Place(Place):
        def step(self, cc):
            st = super().step(cc)
            if st != Status.RUNNING:
                return st
            o = cc.scene.obj(name)
            gap = float(o.base[2]) - float(cc.scene.support_z(np.asarray(o.pos, float)[:2]))
            still = float(np.linalg.norm(o.vel[:3])) < 0.02
            if (cc.t >= getattr(self, "t_end", 1e9) and still and gap <= float(tune.get("place_near_m", 0.004))
                    and o.tilt_deg < 8.0):
                self.hand_since = getattr(self, "hand_since", None) or cc.t
                if cc.t - self.hand_since >= 0.2:
                    cc.mark(skill="precision", event="placed_on_fingertips", gap_mm=round(1e3 * gap, 1))
                    return Status.DONE
            else:
                self.hand_since = None
            return st

    m_g = 9.81 * float(obj.get("mass", 0.05) or 0.05)

    R_rest0 = np.asarray(o0.R, float).copy()
    roll_ax = None
    for prt in obj.get("parts", []):
        if prt.get("name") == pl["site"].info.get("part") and str(prt.get("primitive", "")).lower() in ("cylinder", "capsule"):
            ax_o = quat_to_mat(prt.get("quat", [1, 0, 0, 0]))[:, 2]
            if abs(float(ax_o[2])) < 0.7:
                roll_ax = ax_o

    def place(n: str, spot_xy, yaw_deg, *, after: str) -> list:
        if tune.get("low_carry", True) and not tune.get("low_soft_carry", False):
            _, LP = low_carry_class()
            return [Step(n, LP(S, name, [float(spot_xy[0]), float(spot_xy[1])], R_rest0, roll_axis_o=roll_ax,
                               support_N=min(0.3, 0.5 * m_g), ik_kw=dict(ik_kw, trunk=False)), lane=S, after=after)]
        return [Step(n, _Place(S, name, spot_xy=[float(spot_xy[0]), float(spot_xy[1])], trunk=False,
                               support_N=min(0.3, 0.5 * m_g)), lane=S, after=after, overlap_s=0.2)]

    def release(after: str) -> list:
        if tune.get("low_release", True):
            LR = low_release_class()
            return [Step(f"{S}_release", LR(S, name, sh, ik_kw=dict(ik_kw, trunk=False)), lane=S, after=after,
                         when=api.step_over(f"{S}_hold"))]
        return [Step(f"{S}_release", PinchRelease(S, name, sh, soft=True, unpress=True), lane=S, after=after,
                     when=api.step_over(f"{S}_hold"))]

    transport = (_soft_transport(S, name, tune) if tune.get("low_soft_carry", False)
                 else _low_transport(S, name, tune, ik_kw) if tune.get("low_carry", True)
                 else _lib_soft_transport(S, name, tune)
                 if (tune.get("low_lib_soften") is not None or tune.get("low_lib_slew") is not None) else None)
    regrasp = None
    if tune.get("low_liftoff", True):
        LO = liftoff_class()
        regrasp = [Step(f"{S}_liftoff", LO(S, name, clear_m=float(tune.get("low_liftoff_clear_m", 0.004)), ik_kw=ik_kw),
                        lane=S, after=f"{S}_pinch")]

    meta = {"mode": "sweep", "gtype": pl["gtype"], "type_name": TYPE_NAMES.get(pl["gtype"]), "az": round(pl["az"], 1),
            "low": pl["diag"], "fails": pl.get("fails")}
    return api.GraspSteps(steps=steps, hold_step=f"{S}_hold", release=release, grasped_step=f"{S}_pinch", place=place,
                          grasp_type=int(pl["gtype"]), shape=sh, meta=meta, transport=transport, regrasp=regrasp)


def low_carry_class():
    from hoigenbench.skills import _b2util as U
    from hoigenbench.skills.context import Skill, Status
    from hoigenbench.skills.pinch import sync_driver
    from hoigenbench.skills.reach import ArmDriver

    class LowCarry(Skill):
        """The bench transport for a light object held in a fingertip pinch: the OBJECT frame along one minimum-jerk
        track to goal(ctx) (peak speed <= v_max), mapped to the wrist through the hand-object transform captured from
        the COMMANDED wrist (continuous with the previous step: the arm's sag stays homed out), a slow integral of the
        measured object position error (frozen while the object moves in the hand), the per-tick arm solve warm-started
        and without keep-outs (the held object is 10 cm over the table). Arm lane only (the hold step keeps the grip).
        The library Carry's solve with the table / forearm keep-outs stalled for 0.25 s at this reach and then jumped
        15 mm in one tick, which threw the pen out of the pinch. Same tolerances and DONE / FAILED rules as
        skills.transport.Carry (hold_T None: holds the pose until superseded)."""
        name = "low_carry"

        def __init__(self, side, obj, goal, T=None, hold_T=0.0, *, tol_m=0.06, tol_deg=30.0, v_max=0.4, ki=1.5,
                     off_max=0.02, ik_kw=None, timeout_s=10.0, rate_deg_s=90.0):
            self.side, self.obj, self.goal, self.T, self.hold_T = side, obj, goal, T, hold_T
            self.rate_deg_s = float(rate_deg_s)
            self.tol_m, self.tol_deg, self.v_max, self.ki, self.off_max = tol_m, tol_deg, v_max, ki, off_max
            self.ik_kw = dict(ik_kw or {})
            self.timeout_s = timeout_s
            self.claims = (f"{side}_arm",)

        def start(self, ctx):
            U.claim_arm(ctx, self.side, self)
            drv = ArmDriver.of(ctx, self.side)
            p_w, R_w = drv.commanded_wrist(ctx)
            p_o, R_o = U.object_pose(ctx, self.obj)
            self.p_rel, self.R_rel = R_o.T @ (np.asarray(p_w, float) - p_o), R_o.T @ np.asarray(R_w, float)
            g = self.goal(ctx)
            self.Gp, self.GR = np.asarray(g.p, float), np.asarray(g.R, float)
            d = float(np.linalg.norm(self.Gp - p_o))
            ang = math.degrees(np.linalg.norm(U.rv(self.GR @ R_o.T)))
            T = float(self.T) if self.T else max(0.5, 0.7 + 2.4 * d)
            T = max(T, 1.875 * d / max(self.v_max, 1e-3), ang / 90.0)
            self.track = U.PoseTrack(p_o, R_o)
            self.t_end = self.track.add(ctx.t, T, p=self.Gp, R=self.GR)
            self.t_expected_end = self.t_end + (self.hold_T or 0.0)
            self.off = np.zeros(3)
            self.t_arr = None
            self.rel_prev = None
            # the arm's keep-outs (table, body, other arm), each relaxed to the clearance the commanded pose has now
            # if it already intrudes (no snap at the hand-over), so the solve cannot dive the hand into the table
            # (the knife's shake without keep-outs: the hand dived 100 mm onto the table)
            self.ko = None
            try:
                import dataclasses as _dc
                from hoigenbench.skills.reach import keep_outs
                ko = keep_outs(ctx, self.side, exclude=(self.obj,)) or []
                ctx.kin.set_commanded(ctx.cmd.targets)
                cl = ctx.kin.clearances(self.side, ko)
                out = []
                for i, k in enumerate(ko):
                    c = cl.get(k.name or f"{k.kind}{i}") or {}
                    m1 = getattr(k, "margin", None)
                    if c and m1 is not None and _dc.is_dataclass(k) and min(c.values()) < float(m1):
                        k = _dc.replace(k, margin=float(min(c.values())) - 0.001)
                    out.append(k)
                self.ko = out
            except Exception as e:                                # noqa: BLE001
                ctx.mark(skill=self.name, event="keep_out_error", err=str(e)[:120])

        def _solve_apply(self, ctx, p_w, R_w):
            """Per-tick arm solve, its joint targets rate-limited (rate_deg_s): a warm-started solve that changes branch
            (the knife's shake: the hand dived 100 mm onto the table in 0.25 s) becomes a bounded move; a solve
            that misses its goal by > 25 mm keeps the previous targets (a stall, not a dive)."""
            kw = dict(self.ik_kw)
            if getattr(self, "ko", None):
                kw["keep_out"] = self.ko
            sol = U.solve_arm(ctx, self.side, p_w, R_w, **kw)
            idx = ctx.cmd.index
            if float(sol.pos_err_m) > 0.025:
                if not getattr(self, "_warned", False):
                    ctx.mark(skill=self.name, obj=self.obj, event="ik_far", err_mm=round(1e3 * float(sol.pos_err_m), 1))
                    self._warned = True
                ctx.kin.set_commanded(ctx.cmd.targets)
                return
            lim = math.radians(self.rate_deg_s) * ctx.dt
            tg = {k: float(ctx.cmd.targets[idx[k]]) + float(np.clip(v - float(ctx.cmd.targets[idx[k]]), -lim, lim))
                  for k, v in sol.targets.items() if k in idx}
            U.apply_targets(ctx, tg)
            sync_driver(ctx, self.side, p_w, R_w, sol)

        def step(self, ctx):
            t = ctx.t
            p_o, R_o = U.object_pose(ctx, self.obj)
            p_t, R_t = self.track.at(t)
            # slip gate: the object moving relative to the hand (> 20 mm/s) freezes the integral
            p_h, R_h = U.hand_pose(ctx, self.side)
            rel = np.asarray(R_h, float).T @ (p_o - np.asarray(p_h, float))
            slip = self.rel_prev is not None and float(np.linalg.norm(rel - self.rel_prev)) / ctx.dt > 0.02
            self.rel_prev = rel
            e = p_t - p_o
            if not slip and float(np.linalg.norm(e)) < 0.05:
                self.off = U.clip_norm(self.off + self.ki * ctx.dt * e, self.off_max)
            p_w = p_t + self.off + R_t @ self.p_rel
            R_w = R_t @ self.R_rel
            self._solve_apply(ctx, p_w, R_w)
            # the planned object acceleration 80 ms ahead, for the hold's grip (anticipation, as the library Carry does)
            h_, tl_ = 1.0 / 60.0, t + 0.08
            ctx.blackboard[f"a_planned_{self.obj}"] = (self.track.at(tl_ + h_)[0] - 2 * self.track.at(tl_)[0]
                                                      + self.track.at(tl_ - h_)[0]) / (h_ * h_)
            ok = (float(np.linalg.norm(p_o - self.Gp)) <= self.tol_m and
                  math.degrees(np.linalg.norm(U.rv(R_o @ self.GR.T))) <= self.tol_deg)
            if t < self.t_end:
                return Status.RUNNING
            if self.hold_T is None:
                return Status.RUNNING
            if ok and self.t_arr is None:
                self.t_arr = t
            if self.t_arr is not None and t - self.t_arr >= self.hold_T:
                ctx.mark(skill=self.name, obj=self.obj, event="arrived", err_mm=round(1e3 * float(np.linalg.norm(p_o - self.Gp)), 1))
                return Status.DONE
            if t > self.t_end + 2.0 and self.t_arr is None:
                ctx.mark(skill=self.name, obj=self.obj, event="not_arrived", err_mm=round(1e3 * float(np.linalg.norm(p_o - self.Gp)), 1))
                return Status.FAILED
            return Status.RUNNING

    class LowPlace(LowCarry):
        """Set the held object down at spot_xy in its start attitude: LowCarry to `clear` m over the support there,
        then a guarded descent at v_down until the support carries the object (contact >= support_N) or it rests on
        the support within near_m and is still, for 0.15 s. The vertical integral is off during the descent (it must
        not press the object into the table). FAILED after timeout_s."""
        name = "low_place"

        def __init__(self, side, obj, spot_xy, R_rest, *, clear=0.015, v_down=0.025, support_N=0.05, near_m=0.002,
                     roll_axis_o=None, depth_extra=0.03, **kw):
            self.spot_xy, self.R_rest = np.asarray(spot_xy, float)[:2], np.asarray(R_rest, float)
            self.depth_extra = float(depth_extra)
            # roll_axis_o: a round part's long axis (object frame) about which the object may have rolled in the pinch;
            # the place then only levels that axis (keeps the roll: commanding it back rolled the pen out of the pinch
            # during the place carry) and keeps the yaw
            self.roll_axis_o = None if roll_axis_o is None else np.asarray(roll_axis_o, float)
            self.clear, self.v_down, self.support_N, self.near_m = clear, v_down, support_N, near_m
            super().__init__(side, obj, self._goal_fn, T=None, hold_T=None, **kw)
            self.timeout_s = kw.get("timeout_s", 8.0)

        def _goal_fn(self, ctx):
            from hoigenbench.skills.kin import Pose
            zs = float(ctx.scene.support_z(self.spot_xy))
            R_g = self.R_rest
            if self.roll_axis_o is not None:
                _, R_c = U.object_pose(ctx, self.obj)
                a = R_c @ self.roll_axis_o
                ah = np.array([a[0], a[1], 0.0])
                if float(np.linalg.norm(ah)) > 1e-6:
                    ah = ah / float(np.linalg.norm(ah))
                    w = np.cross(a, ah)
                    ang = math.atan2(float(np.linalg.norm(w)), float(a @ ah))
                    R_g = (U.rot_about(w, ang) @ R_c) if float(np.linalg.norm(w)) > 1e-9 else R_c.copy()
            return Pose(np.array([self.spot_xy[0], self.spot_xy[1], zs + self.clear]), R_g)

        def start(self, ctx):
            super().start(ctx)
            self.t_touch = None
            self.descending = False

        def step(self, ctx):
            t = ctx.t
            if t >= self.t_end and not self.descending:
                # the vertical integral stops here but its value is KEPT (it holds the arm's sag out; zeroing it lifted
                # the hand ~10 mm and the descent ended 10-17 mm over the table: 'no_touch', the object dropped);
                # the descent runs until the table carries the object, at most depth_max below the goal
                self.descending = True
                self.t_desc = t
            if self.descending:
                dz = min(self.v_down * (t - self.t_desc), self.clear + self.depth_extra)
                p_o, R_o = U.object_pose(ctx, self.obj)
                p_t = self.Gp - np.array([0.0, 0.0, dz])
                e = p_t - p_o
                e[2] = 0.0
                if float(np.linalg.norm(e)) < 0.05:
                    self.off = U.clip_norm(self.off + self.ki * ctx.dt * e, self.off_max)
                p_w = p_t + self.off + self.GR @ self.p_rel
                R_w = self.GR @ self.R_rel
                self._solve_apply(ctx, p_w, R_w)
                o = ctx.scene.obj(self.obj)
                gap = float(o.base[2]) - float(ctx.scene.support_z(np.asarray(o.pos, float)[:2]))
                F_sup = float(ctx.scene.contact_force(self.obj, "table"))
                still = float(np.linalg.norm(o.vel[:3])) < 0.02
                if F_sup >= self.support_N or (gap <= self.near_m and still):
                    self.t_touch = self.t_touch or t
                    if t - self.t_touch >= 0.15:
                        ctx.mark(skill=self.name, obj=self.obj, event="placed", gap_mm=round(1e3 * gap, 1),
                                 F_sup=round(F_sup, 3), xy_err_mm=round(1e3 * float(np.linalg.norm(np.asarray(o.pos, float)[:2] - self.spot_xy)), 1))
                        return Status.DONE
                else:
                    self.t_touch = None
                if t - self.t_desc > (self.clear + self.depth_extra) / self.v_down + 1.0:
                    ctx.mark(skill=self.name, obj=self.obj, event="no_touch", gap_mm=round(1e3 * gap, 1))
                    return Status.DONE
                return Status.RUNNING
            super().step(ctx)
            return Status.RUNNING

    return LowCarry, LowPlace


def low_release_class():
    from hoigenbench.skills import _b2util as U
    from hoigenbench.skills.context import GRIPS, STIFF, Skill, Status
    from hoigenbench.skills.pinch import PinchGrip, sync_driver
    from hoigenbench.skills.reach import ArmDriver

    class LowRelease(Skill):
        """Let go of a low object resting on the table: unload the digits to just short of their closing depth
        (T_unload), open them back along the sweep (the fingertips slide outward on the table, T_open), and once no
        digit touches lift the hand straight up `back_off` m (world vertical; PinchRelease withdraws along the
        object's axis, which for a lying battery is horizontal: it dragged the battery 74 mm and turned it 159 deg).
        The arm holds its commanded pose until then. DONE when withdrawn and free; never FAILED."""
        name = "low_release"

        def __init__(self, side, obj, shape, *, T_unload=0.15, T_open=0.35, back_off=0.05, T_back=0.5, ik_kw=None):
            self.side, self.obj, self.shape = side, obj, shape
            self.T_unload, self.T_open, self.back_off, self.T_back = T_unload, T_open, back_off, T_back
            self.ik_kw = dict(ik_kw or {})
            self.claims = (f"{side}_arm", f"{side}_hand")

        def start(self, ctx):
            U.claim_arm(ctx, self.side, self)
            bb = ctx.blackboard
            g = bb.get(f"pinch_grip_{self.obj}")
            self.af0 = dict(g.af) if isinstance(g, PinchGrip) else dict(bb.get(f"pinch_af_{self.obj}") or {})
            self.a_c = dict(g.a0) if isinstance(g, PinchGrip) else dict(self.af0)
            self.e0 = {c: float(ctx.cmd.grip[GRIPS.index(c)]) for c in self.shape.channels}
            self.floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
            drv = ArmDriver.of(ctx, self.side)
            p_w, R_w = drv.commanded_wrist(ctx)
            self.track = U.PoseTrack(p_w, R_w)
            self.t0, self.t_back, self.free_since = ctx.t, None, None
            self.t_expected_end = ctx.t + self.T_unload + self.T_open + self.T_back + 0.3
            self.s_h0 = float(ctx.cmd.stiffness[STIFF.index(f"{self.side}_hand")])

        def step(self, ctx):
            t = ctx.t
            try:
                if ArmDriver.of(ctx, self.side).superseded(self):
                    return Status.DONE
            except Exception:
                pass
            u1 = U.minjerk((t - self.t0) / self.T_unload)
            u2 = U.minjerk((t - self.t0 - self.T_unload) / self.T_open)
            af = {}
            for f in self.af0:
                a_un = min(self.a_c.get(f, self.af0[f]), 1.0) - 0.1
                af[f] = (self.af0[f] + u1 * (a_un - self.af0[f])) if u2 <= 0 else (a_un + u2 * (0.0 - a_un))
            U.apply_targets(ctx, U.hand_targets_per_finger(self.shape, af))
            for c in self.shape.channels:
                ctx.cmd.effort(c, self.e0[c] + u1 * (self.floor - self.e0[c]))
            U.set_efforts(ctx, self.shape.idle, 0.1)
            ctx.cmd.stiff(f"{self.side}_hand", self.s_h0 + max(u2, 0.0) * (1.0 - self.s_h0))
            touching = bool(U.hand_links_on(ctx, self.side, self.obj, 0.05))
            self.free_since = None if touching else (self.free_since or t)
            if self.t_back is None and u2 >= 0.5 and ((self.free_since is not None and t - self.free_since >= 0.03)
                                                       or t - self.t0 > self.T_unload + self.T_open + 0.8):
                self.t_back = self.track.add(t, self.T_back, p=self.track.p_end + np.array([0.0, 0.0, self.back_off]))
                if touching:
                    ctx.mark(skill=self.name, event="sticky", links=U.hand_links_on(ctx, self.side, self.obj, 0.05))
            p, R = self.track.at(t)
            sol = U.solve_arm(ctx, self.side, p, R, **self.ik_kw)
            U.apply_targets(ctx, sol.targets)
            sync_driver(ctx, self.side, p, R, sol)
            if self.t_back is not None and t >= self.t_back and not touching:
                ctx.mark(skill=self.name, event="released")
                return Status.DONE
            return Status.RUNNING

    return LowRelease


def _low_transport(S, name, tune, ik_kw):
    from hoigenbench.grasp import protocol
    from hoigenbench.skills.executor import Step
    LC, _ = low_carry_class()

    def transport(n, goal, *, after, T=None, hold_T=0.0):
        return Step(n, LC(S, name, goal, T=T, hold_T=hold_T, tol_m=protocol.TOL_M, tol_deg=protocol.TOL_DEG,
                          ik_kw=dict(ik_kw, trunk=False)), lane=S, after=after)
    return transport


def _lib_soft_transport(S, name, tune):
    """(Opt-in, off by default) The bench's default transport (protocol: skills.transport.Carry of the object
    frame, its tolerances) with Carry's own soften_keep_out option = tune["low_lib_soften"] (s, or
    True: the carry's duration). Used only with low_carry False (the library Carry instead of the family's LowCarry):
    the validation of that option against the family's keep-out snap. (Opt-in, off by default) tune["low_lib_slew"]
    = Carry's cmd_slew (m/s; ArmDriver's command slew limit), alone or with low_lib_soften; None = unchanged."""
    from hoigenbench.grasp import protocol
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.transport import Carry
    soft = tune.get("low_lib_soften")
    slew = tune.get("low_lib_slew")
    kw = {} if slew is None else {"cmd_slew": float(slew)}

    def transport(n, goal, *, after, T=None, hold_T=0.0):
        return Step(n, Carry(S, name, goal=goal, T=T, hold_T=hold_T, tol_m=protocol.TOL_M, tol_deg=protocol.TOL_DEG,
                             soften_keep_out=soft, **kw), lane=S, after=after)
    return transport


def _soft_transport(S, name, tune):
    """The bench's transport (skills.transport.Carry of the object frame, its tolerances) with the arm's keep-outs that
    the commanded pose already violates relaxed to their current clearance and ramped back over the movement
    (ArmDriver.soften_keep_out, as Reach does at its start). The sweep pinch ends with the fingertips on the table and
    the arm command ~15 mm under the hand (the arm's sag at this reach, homed out); the Carry's per-tick solve with the
    table keep-out (fingers 3 mm) then snapped the command up in one tick and the pen / knife were jerked out of the
    pinch at the lift's start (hand +7 mm in 50 ms, both tips to 0 N). obj_integrate (Carry's opt-in)
    "slip": the object-pose integral frozen while the object moves in the hand."""
    from hoigenbench.grasp import protocol
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.reach import ArmDriver
    from hoigenbench.skills.transport import Carry
    T_soft = float(tune.get("low_soft_T", 0.8))
    oi = tune.get("low_obj_integrate", "slip")

    class SoftCarry(Carry):
        def start(self, ctx):
            super().start(ctx)
            try:
                ArmDriver.of(ctx, self.side).soften_keep_out(ctx, T_soft)
            except Exception as e:                                # noqa: BLE001
                ctx.mark(skill="precision", event="soften_error", err=str(e)[:100])

    def transport(n, goal, *, after, T=None, hold_T=0.0):
        kw = {"obj_integrate": oi} if oi is not None else {}
        return Step(n, SoftCarry(S, name, goal=goal, T=T, hold_T=hold_T, tol_m=protocol.TOL_M, tol_deg=protocol.TOL_DEG,
                                 **kw), lane=S, after=after)
    return transport


# ---- light-object grip (priority 2): a robust force estimate, a load-scaled goal, a compliant pinch ----------------
class _LazyG:
    cls = None


def light_hold_class():
    """PinchHold with LightGrip (a PinchGrip subclass): per-digit force goal max(F_min, sm x m |g + a| / n), sm = the
    summed-normal / load ratio (5: inside the derived human band 4.5-6.2 of the grip-load v2) and a = the hand's
    measured acceleration (finite differences of the hand link's position, low-passed: the anticipation of the load
    of arm movements, Flanagan & Wing 1993), or the planned one when a carry publishes it; the measured tip force is
    taken through a median of the last k frames (the soft pads' contact force jumps from frame to frame) before
    PinchGrip's own low-pass and dead band. F_min (CHOSEN) is the per-digit force that keeps the pads loaded."""
    if _LazyG.cls is not None:
        return _LazyG.cls
    from hoigenbench.skills import _b2util as U
    from hoigenbench.skills.pinch import PinchGrip, PinchHold

    class LightGrip(PinchGrip):
        def __init__(self, info, shape, af0, *, mass_kg, sm: float = 5.0, F_min: float = 0.25, k_med: int = 5,
                   tau_a: float = 0.08, a_max: float = 20.0, t_hold: float = 1.0, tau_relax: float = 0.8,
                   F_start: float = 1.0, **kw):
            super().__init__(info, shape, af0, mass_kg=mass_kg, **kw)
            self.sm, self.F_min, self.k_med, self.tau_a, self.a_cap = sm, F_min, int(k_med), tau_a, a_max
            # the grip is kept at the closing force through the pick-up (t_hold s) and then relaxes toward the light
            # goal with time constant tau_relax (people hold the load-phase grip and relax it over ~1 s; relaxing at
            # once let a 3 g cap slip out 0.4 s into the lift, first trial)
            self.t_hold, self.tau_relax, self.F_start = t_hold, tau_relax, F_start
            self._t, self._t0 = None, None
            self.buf = {f: [] for f in self.fingers}
            self.p_prev = self.v_prev = None
            self.a_est = np.zeros(3)

        def goal(self, a_planned=None) -> float:
            a = np.zeros(3) if a_planned is None else np.asarray(a_planned, float)
            load = self.mass * float(np.linalg.norm(np.array([0.0, 0.0, 9.81]) + a))
            g = max(self.F_min, self.sm * load / len(self.fingers))
            if self._t is not None and self._t0 is not None:
                dt_ = self._t - self._t0
                F_r = self.F_start if dt_ < self.t_hold else self.F_start * math.exp(-(dt_ - self.t_hold) / self.tau_relax)
                g = max(g, F_r)
            return g

        def update(self, ctx, side, obj, tips, a_planned=None):
            self._t = ctx.t
            if self._t0 is None:
                self._t0 = ctx.t
            tf = {}
            for f in self.fingers:
                b = self.buf[f]
                b.append(float(tips.get(f, 0.0)))
                if len(b) > self.k_med:
                    b.pop(0)
                tf[f] = float(np.median(b))
            p_h, _ = U.hand_pose(ctx, side)
            p_h = np.asarray(p_h, float)
            if self.p_prev is not None:
                v = (p_h - self.p_prev) / self.dt
                if self.v_prev is not None:
                    a_raw = U.clip_norm((v - self.v_prev) / self.dt, self.a_cap)
                    k = self.dt / max(self.tau_a, self.dt)
                    self.a_est = self.a_est + k * (a_raw - self.a_est)
                self.v_prev = v
            self.p_prev = p_h
            a_use = a_planned if a_planned is not None else self.a_est
            q, eff, diag = super().update(ctx, side, obj, tf, a_use)
            diag["a_est"] = [round(float(x), 2) for x in self.a_est]
            return q, eff, diag

    class LightHold(PinchHold):
        name = "light_hold"

        def __init__(self, side, obj, shape=None, *, light_kw: dict | None = None, **grip_kw):
            super().__init__(side, obj, shape, grip_mode="depth", **grip_kw)
            self.light_kw = dict(light_kw or {})

        def start(self, ctx):
            self.shape = self.shape or ctx.blackboard.get(f"pinch_shape_{self.obj}")
            bb = ctx.blackboard
            af = bb.get(f"pinch_af_{self.obj}") or {c.split("_")[1]: float(bb.get(f"pinch_a_{self.obj}", 1.15))
                                                     for c in self.shape.channels}
            g = LightGrip(ctx.info, self.shape, af, mass_kg=float(ctx.scene.obj(self.obj).mass), mode="depth",
                          **self.grip_kw, **self.light_kw)
            bb[f"pinch_grip_{self.obj}"] = g
            self.grip = g
            self.t_lost = None
            self.t_diag = -1.0

        def step(self, ctx):
            st = super().step(ctx)
            if ctx.t - self.t_diag >= 0.25:
                self.t_diag = ctx.t
                d = ctx.blackboard.get(f"grip_diag_{self.obj}") or {}
                ctx.mark(skill=self.name, event="grip", F_goal=round(float(d.get("F_goal", 0.0)), 3), tips=d.get("tips"),
                         af=d.get("af"), a=d.get("a_est"), reflexes=d.get("reflexes"))
            return st

    _LazyG.cls = (LightGrip, LightHold)
    return _LazyG.cls
