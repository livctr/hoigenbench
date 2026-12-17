"""Hand shapes as one aperture scalar, for any grasp type, both hands, the subject's own hand.

    hm = HandModel(info, side="R")                      # per side, once
    hs = hm.shape("wrap", radius=0.034, tilt_deg=30, thumb="body")      # HandShape
    hs = hm.shape("wrap", radius=r, obj=scene.obj("cup"), fingers=("middle", "ring", "little"))   # short open cup
    hs = hm.shape("tripod", radius=0.0152, h=0.011, preload=(0.004, 0.004))
    hs = hm.shape("pinch", radius=0.01)                 # pad opposition (thumb-index) for small items
    q = hs.at(a)              # a = -1 open (preshape, fingers extended), 0 grasp preshape, 1 pads at the surface,
                              # > 1 squeeze (flexors past contact; the grip channel sets the force)
    q = hs.closure(u)         # the validated closure recipe as ONE progress u in [0, 1] (wrap: fingers to contact by
                              # 0.4 and squeezing from 0.4, the thumb trailing from 0.5, its squeeze from 0.8)
    hs.thumb_ok(q) -> (ok, violations)                  # thumb inside the comfort envelope of its grasp family
    hs.channels -> grip channel names taking part; hs.idle -> channels to relax (low effort, relaxed targets)
    hs.efforts -> suggested grip efforts per channel (the validated recipe's, descriptive)
    hs.wrist_for(obj_view, region=(h, az), standoff=0) -> kin.Pose   # the hand link at contact (no press)
    hs.candidates(obj_view, h=None, azs=None) -> [(az, Pose)]       # for kin.choose (pick a reachable azimuth)
    hs.approach_dir_local -> unit vector (hand frame) of the final straight-in approach; hs.approach_dir(R) in world
    hm.measured(obs) -> dict actuator -> angle          # the hand as it is now (for q_contact in grip regulation)
    hm.aperture_m(q) -> thumb-index tip distance on the private model (for MGA scheduling)
    hm.relaxed() -> the resting hand (the body's own initial hand posture)

Backends (reuse, not rewrite): hoigenbench.grasping (`shape`, `approach`) for the tripod and pad pinches, solved on the
subject's own hand (grasps.set_subject(info["constants"]["subject"]); the v2 and v3 hands share joint axes and
geometry, the v3 hand only re-states the thumb ranges, and the solved tripod / pinch postures sit inside the v3
ranges: checked in tests/test_skills_hand.py); hoigenbench/validation/grasp_wrap.py `cached_plan` for the natural
C-approach wrap (thumb on the body; validated 6/6 on the glass), for either hand (plan_wrap's left-hand solve was
fixed 2026-11-13: it is now the exact mirror of the right solve, 0.002 mm / 0.001 deg). The 80 mm cup needs a
3-finger wrap: `fingers=("middle", "ring", "little")`, the index kept out of the opening, which the rubric's cyl
predicate accepts (palm + thumb + >= 2 long fingers, azimuth gap <= 200 deg).

Wrap defaults (chosen from the object's height when `obj` / `height` is given; numbers descriptive, from a
reach scan): a short container (height < 0.12 m) gets the palm contact at
h = clip(0.75 height, 0.04, 0.06), knuckle tilt 15 deg, thumb pad window (h - 5 mm, min(h + 25 mm, rim - 12 mm)),
12 mm thumb clearance outside the rim; a tall object gets h 0.055, tilt 20, thumb window (h + 5, h + 65) mm. The
tilt sets how high the wrist sits: on the 80 mm cup tilt 20 / palm 45 mm (the de-risk plan) puts the wrist 22 mm
above the table and the forearm cannot clear it at any azimuth; tilt 15 / palm 60 mm puts it at 32 mm and the arm
reaches it with 6 mm of forearm clearance (kin.solve).

Thumb comfort (`thumb_ok`): every thumb joint at least `cmc_margin_deg` (6) inside this body's own range (the v3 hand
states the CMC ranges anatomically per rig, so the SOMA-anchored CMC numbers of grasping.THUMB_ENVELOPES do not
apply), the MCP / IP inside the grasp family's anatomical window (grasping.THUMB_ENVELOPES: "power" for wraps, "pad"
for tripod / pinches), and not two joints near their range ends at once. The 6 deg margin is grasping's END_MARGIN
convention, not a validated human threshold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "little")
LONG = ("index", "middle", "ring", "little")
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
END_MARGIN_DEG = 6.0
SIDE = {"L": "Left", "R": "Right"}
# MCP / IP windows (deg, anatomical flexion: the same meaning on every rig) per grasp family, from
# hoigenbench.agents.reference.grasps.THUMB_ENVELOPES ("power" / "pad"; sources there)
THUMB_WINDOWS = {"power": {"thumb_mcp_flex": (-9.0, 35.0), "thumb_ip_flex": (-5.0, 45.0)},
                 "pad": {"thumb_mcp_flex": (-9.0, 30.0), "thumb_ip_flex": (-15.0, 45.0)},
                 "functional": {"thumb_mcp_flex": (0.0, 45.0), "thumb_ip_flex": (-5.0, 35.0)}}
# the validated wrap closure recipe (validation/cup_of_water.py CFG["wrap"], 6/6 seeds on the glass)
WRAP_RECIPE = dict(fingers_by=0.4, squeeze_from=0.4, thumb_from=0.5, thumb_squeeze_from=0.8, squeeze=0.08,
                   thumb_squeeze=0.5, index_squeeze=1.0, approach_deg=40.0)
WRAP_EFFORTS = {"thumb": 0.15, "thumb_hold": 0.05, "index": 0.06, "middle": 0.06, "ring": 0.06, "little": 0.06}

_SHARED: dict[str, object] = {}


def _shared_kin(info: dict):
    """One private kinematic model per scene XML, shared by both hands (FK for apertures)."""
    from .kin import Kin
    key = info["scene_xml_path"]
    if key not in _SHARED:
        _SHARED[key] = Kin(info)
    return _SHARED[key]


def _minjerk(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def _rotz(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _frame_from_axis(axis) -> np.ndarray:
    """A rotation whose z is `axis` and whose x is world +x projected off the axis (grasping's azimuth convention:
    0 = world +x projected off the axis, 90 = the next axis counter-clockwise seen from +axis)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - (ref @ a) * a
    e1 /= np.linalg.norm(e1)
    return np.c_[e1, np.cross(a, e1), a]


@dataclass
class HandShape:
    kind: str                                  # "wrap" | "tripod" | "pinch" | "sphere" | "hook" | "flat"
    side: str
    radius: float
    options: dict = field(default_factory=dict)
    channels: tuple[str, ...] = ()
    idle: tuple[str, ...] = ()
    approach_dir_local: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0]))
    # filled by HandModel.shape
    q_open: dict = field(default_factory=dict)
    q_pre: dict = field(default_factory=dict)
    q_closed: dict = field(default_factory=dict)
    q_squeezed: dict = field(default_factory=dict)  # at a = 2
    efforts: dict = field(default_factory=dict)
    lo: dict = field(default_factory=dict)          # joint range per actuator (rad; curl: actuator range)
    hi: dict = field(default_factory=dict)
    T_obj: tuple | None = None                 # wrap: (pos, R) of the hand link in the object frame (palm at az 0)
    plan_report: dict = field(default_factory=dict)
    shoulder_az_offset: float = 0.0
    shoulder: np.ndarray | None = None
    _model: object = None

    # -- the aperture scalar ---------------------------------------------------------------------------------------
    def _clip(self, q: dict) -> dict:
        out = {}
        m = math.radians(END_MARGIN_DEG)
        for k, v in q.items():
            lo, hi = self.lo.get(k, -np.inf), self.hi.get(k, np.inf)
            if k.endswith("_curl"):
                out[k] = float(np.clip(v, lo, hi))
            else:
                out[k] = float(np.clip(v, min(lo + m, 0.5 * (lo + hi)), max(hi - m, 0.5 * (lo + hi))))
        return out

    def at(self, a: float, roll: float | None = None) -> dict[str, float]:
        """Hand targets at aperture a: [-1, 0] open -> preshape, [0, 1] preshape -> contact posture (wrap: the long
        fingers reach contact by `fingers_by`, the thumb trails from `thumb_from`), (1, 2] contact -> squeezed (a = 2:
        `squeeze` rad past contact on the flexors, 1.5x on the curl tendons, the thumb scaled by `thumb_squeeze`,
        the index by `index_squeeze`; tripod / pinch: the pads aimed `squeeze_m` further inside the wall). Never
        nearer than 6 deg to a joint stop (curl tendons: their actuator range).
        `roll` in [-1, 1] (tripod only, a > 1): the preloaded pads rolled round the part's axis (grasping's tripod
        roll, + = counter-clockwise seen from above = unscrewing; ~20 deg of extra cap turn per stroke); the rolled
        postures are solved on a 0.1 grid on first use and interpolated (twist.py's strokes call it)."""
        a = float(np.clip(a, -1.0, 2.0))
        if roll is not None and a > 1.0 and self.options.get("_roll_fn") is not None:
            return self._rolled(a, float(np.clip(roll, -1.0, 1.0)))
        keys = self.q_pre.keys()
        if a <= 0.0:
            w = a + 1.0
            q = {k: (1 - w) * self.q_open[k] + w * self.q_pre[k] for k in keys}
        elif a <= 1.0:
            if self.kind == "wrap":
                o = self.options
                sf = _minjerk(a / max(o["fingers_by"], 1e-3))
                st = _minjerk((a - o["thumb_from"]) / max(1.0 - o["thumb_from"], 1e-3))
                q = {k: self.q_pre[k] + (st if "thumb" in k else sf) * (self.q_closed[k] - self.q_pre[k]) for k in keys}
            else:
                q = self._table(a)
        else:
            w = a - 1.0
            q = {k: (1 - w) * self.q_closed[k] + w * self.q_squeezed[k] for k in keys}
        return self._clip(q)

    def _rolled(self, a: float, roll: float) -> dict[str, float]:
        cache = self.options.setdefault("_roll_cache", {})
        fn = self.options["_roll_fn"]

        def pair(k: int):
            if k not in cache:
                cache[k] = fn(k / 10.0)                 # (closed, squeezed) at roll k / 10
            return cache[k]
        x = roll * 10.0
        k0 = int(math.floor(x))
        k1 = min(k0 + 1, 10)
        f = x - k0
        (c0, s0), (c1, s1) = pair(k0), pair(k1)
        w = a - 1.0
        q = {}
        for k in self.q_pre:
            c = (1 - f) * c0.get(k, self.q_closed[k]) + f * c1.get(k, self.q_closed[k])
            sq = (1 - f) * s0.get(k, self.q_squeezed[k]) + f * s1.get(k, self.q_squeezed[k])
            q[k] = (1 - w) * c + w * sq
        return self._clip(q)

    def closure(self, u: float) -> dict[str, float]:
        """The validated closure as one progress u in [0, 1] (cup_of_water.CupPolicy.wrap_shape): the long fingers
        reach contact by fingers_by and squeeze from squeeze_from (over 0.2), clamping the object against the palm
        before the thumb moves; the thumb closes from thumb_from to 1 and squeezes from thumb_squeeze_from. For
        tripod / pinch: at(2u) (pads to contact over the first half, preload over the second)."""
        u = float(np.clip(u, 0.0, 1.0))
        if self.kind != "wrap":
            return self.at(2.0 * u)
        o = self.options
        sf = _minjerk(u / max(o["fingers_by"], 1e-3))
        st = _minjerk((u - o["thumb_from"]) / max(1.0 - o["thumb_from"], 1e-3))
        wf = _minjerk((u - o["squeeze_from"]) / 0.2)
        wt = _minjerk((u - o["thumb_squeeze_from"]) / 0.2)
        q = {}
        for k in self.q_pre:
            if "thumb" in k:
                c = self.q_pre[k] + st * (self.q_closed[k] - self.q_pre[k])
                q[k] = c + wt * (self.q_squeezed[k] - self.q_closed[k])
            else:
                c = self.q_pre[k] + sf * (self.q_closed[k] - self.q_pre[k])
                q[k] = c + wf * (self.q_squeezed[k] - self.q_closed[k])
        return self._clip(q)

    def _table(self, a: float) -> dict:
        tab = self.options.get("_table")
        if not tab:
            return {k: self.q_pre[k] + a * (self.q_closed[k] - self.q_pre[k]) for k in self.q_pre}
        grid = np.array([g for g, _ in tab])
        out = {}
        for k in self.q_pre:
            out[k] = float(np.interp(a, grid, [q[k] for _, q in tab]))
        return out

    # -- comfort -----------------------------------------------------------------------------------------------------
    def thumb_ok(self, q: dict[str, float], cmc_margin_deg: float = END_MARGIN_DEG) -> tuple[bool, list]:
        """(ok, violations) for the thumb joints in q (rad, keys with the side prefix): each CMC joint at least
        cmc_margin_deg inside this body's range, the MCP / IP inside the grasp family's window (wrap: "power",
        tripod / pinch: "pad") and >= 6 deg from their range ends, and not two joints within 6 deg of an end at once.
        violations: [(joint, deg, (lo_deg, hi_deg), why)]."""
        fam = "power" if self.kind in ("wrap", "sphere", "hook") else "pad"
        win = THUMB_WINDOWS[fam]
        out, ends = [], []
        p = f"{self.side}_"
        for j in THUMB:
            k = p + j
            if k not in q:
                continue
            v = math.degrees(q[k])
            lo, hi = math.degrees(self.lo.get(k, -np.pi)), math.degrees(self.hi.get(k, np.pi))
            m = min(v - lo, hi - v)
            if m < END_MARGIN_DEG:
                ends.append(j)
            if j in win:
                wl, wh = win[j]
                if not (wl - 1e-6 <= v <= wh + 1e-6):
                    out.append((j, round(v, 1), (wl, wh), f"outside the {fam} window"))
            if m < cmc_margin_deg:
                out.append((j, round(v, 1), (round(lo, 1), round(hi, 1)), f"{m:.1f} deg from its range end"))
        if len(ends) >= 2:
            out.append((",".join(ends), None, None, f"{len(ends)} joints near an end"))
        return (not out), out

    # -- placement ---------------------------------------------------------------------------------------------------
    def approach_dir(self, R: np.ndarray) -> np.ndarray:
        """World direction of the final straight-in approach for a hand link rotation R."""
        return np.asarray(R, float) @ self.approach_dir_local

    def _default_az(self, obj) -> float:
        """Azimuth facing the shoulder (the side the hand comes from), turned by shoulder_az_offset."""
        sh = self.shoulder if self.shoulder is not None else np.array([0.16 * (1 if self.side == "R" else -1), -0.38, 1.0])
        Fr = _frame_from_axis(obj.axis)
        v = Fr.T @ (sh - obj.base)
        return math.degrees(math.atan2(v[1], v[0])) + self.shoulder_az_offset

    def wrist_for(self, obj, region=(0.05, 0.0), standoff: float = 0.0):
        """kin.Pose of the hand link that puts this shape's contact surface on `obj` at (h, az). region = (h, az):
        h = contact height above the object's base along its axis (wrap: the palm contact; None = the height the
        shape was planned at; another h slides the planned pose along the axis), az = azimuth of the palm contact
        (wrap) or of the thumb pad (tripod / pinch) in deg (grasping's convention; None = facing the shoulder turned
        by shoulder_az_offset). standoff (m): backed off along the approach direction."""
        from .kin import Pose
        h, az = (tuple(region) + (None,))[:2] if region is not None else (None, None)
        if az is None:
            az = self._default_az(obj)
        if self.kind == "wrap":
            Fr = _frame_from_axis(obj.axis)
            Rz = _rotz(az)
            pos_c, R_c = self.T_obj
            dz = 0.0 if h is None else float(h) - float(self.options["h"])
            p = obj.base + Fr @ (Rz @ (np.asarray(pos_c) + np.array([0.0, 0.0, dz])))
            R = Fr @ Rz @ np.asarray(R_c)
        else:
            G = _grasping(None)
            hh = float(self.options.get("h", 0.011)) if h is None else float(h)
            ap = G.approach(self.options["gtype"], self.side, obj.axis, obj.base, self.radius, region=(hh, az),
                            standoff=0.0, **self.options.get("frame_kw", {}))
            p, R = np.asarray(ap.pos, float), np.asarray(ap.R, float)
        if standoff:
            p = p - standoff * self.approach_dir(R)
        hh = (self.options.get("h") if h is None else h)
        return Pose(p, R, {"kind": self.kind, "side": self.side, "h": None if hh is None else float(hh), "az": float(az),
                           "az_default": region is None or (tuple(region) + (None,))[1] is None, "standoff": float(standoff),
                           "obj": getattr(obj, "name", None)})

    def candidates(self, obj, h=None, azs=None, standoff: float = 0.0) -> list:
        """[(az, Pose)] over azimuths (default: every 20 deg within +-60 of the default azimuth), for kin.choose."""
        az0 = self._default_az(obj)
        azs = azs if azs is not None else [az0 + d for d in (-60, -40, -20, 0, 20, 40, 60)]
        return [(float(a), self.wrist_for(obj, region=(h, a), standoff=standoff)) for a in azs]


def _grasping(info: dict | None):
    """hoigenbench.grasping with its shapes solved on this subject's hand."""
    from hoigenbench import grasping as G
    if info is not None:
        subj = (info.get("constants") or {}).get("subject")
        impl = G._G
        if subj is not None and hasattr(impl, "set_subject"):
            impl.set_subject({k: subj[k] for k in ("set", "version", "id") if k in subj})
    return G


class HandModel:
    def __init__(self, info: dict, side: str):
        self.info, self.side = info, side
        self.prefix = f"{side}_"
        jr = dict(zip(info["joint_names"], np.asarray(info["joint_ranges"], float)))
        ar = dict(zip(info["actuator_names"], np.asarray(info["actuator_ranges"], float)))
        self.names = []
        self.lo, self.hi = {}, {}
        for a in info["actuators"]:
            n = a["name"]
            if not n.startswith(self.prefix) or n.split("_")[1] not in FINGERS:
                continue
            self.names.append(n)
            lo, hi = ar[n]
            if a["kind"] == "joint" and a["target"] in jr:
                lo, hi = max(lo, jr[a["target"]][0]), min(hi, jr[a["target"]][1])
            self.lo[n], self.hi[n] = float(lo), float(hi)
        self._shapes: dict = {}

    @property
    def kin(self):
        return _shared_kin(self.info)

    @property
    def shoulder(self) -> np.ndarray:
        k = self.kin
        q = k.d.qpos.copy()
        try:
            k.d.qpos[:] = k.m.key("init").qpos
            k._fk()
            return k.shoulder(self.side)
        except KeyError:
            return k.shoulder(self.side)
        finally:
            k.d.qpos[:] = q
            k._fk()

    def _subject_body(self):
        from hoigenbench.sim.body import BODY_KEYS
        subj = (self.info.get("constants") or {}).get("subject") or {}
        subject = {k: subj[k] for k in ("set", "version", "id") if k in subj} or None
        body = {k: v for k, v in (self.info.get("body") or {}).items() if k in BODY_KEYS and isinstance(v, str)}
        return subject, body

    def _channels(self, fingers) -> tuple:
        return tuple(f"{self.side}_{f}" for f in fingers)

    def shape(self, kind: str, radius: float, **options) -> HandShape:
        """A HandShape of `kind` for an object of `radius` (m). Shapes are cached per (kind, radius, options).
        wrap options: obj (an ObjectView: profile and height), profile ([[h, r], ...]), height, h (palm contact
          height), tilt_deg, thumb ("body": the C-approach wrap, the only one implemented here), fingers (the long
          fingers that wrap, default all four), thumb_az, thumb_z (pad window), table_clear, rim_clear, approach_deg
          (40), the closure recipe (fingers_by, squeeze_from, thumb_from, thumb_squeeze_from, squeeze,
          thumb_squeeze, index_squeeze), shoulder_az_offset (deg, default +45 R / -45 L), any other plan_wrap kwarg
          via plan_kw={...}.
        tripod options: h (0.011), preload ((0.004, 0.004): a free cap; (0.016, 0.011) on a held cap), squeeze_m
          (0.004 more preload at a = 2), roll, axis_tilt_deg, axis_tilt_dir_deg.
        pinch options: gtype (24 tip pinch, default; 9 palmar pinch), h (0.011), squeeze (rad at a = 2, 0.2)."""
        key = (kind, round(float(radius), 5), repr(sorted((k, repr(v)) for k, v in options.items() if k != "obj")),
               None if options.get("obj") is None else (options["obj"].name, options["obj"].height))
        if key in self._shapes:
            return self._shapes[key]
        if kind == "wrap":
            hs = self._wrap(float(radius), **options)
        elif kind in ("tripod", "pinch"):
            hs = self._pad(kind, float(radius), **options)
        else:
            raise NotImplementedError(f"HandModel.shape({kind!r}): not implemented (wrap, tripod, pinch)")
        try:
            hs.shoulder = self.shoulder
        except Exception:
            hs.shoulder = None
        self._shapes[key] = hs
        return hs

    # -- wrap ---------------------------------------------------------------------------------------------------------
    def _cone(self, radius, obj=None, profile=None, height=None, name="obj"):
        from hoigenbench.validation.grasp_wrap import Cone
        prof = None
        if obj is not None:
            prof = np.asarray(obj.profile, float)
            height = obj.height if height is None else height
            name = obj.name
            sh = (obj.extra or {}).get("shoulder_z")
        else:
            sh = None
        if profile is not None:
            prof = np.asarray(profile, float)
        if prof is not None and len(prof) >= 2:
            # the body below a shoulder (the radius falling > 5 % below its value at the base) or up to the top
            z_top = float(sh) if sh else float(prof[-1, 0])
            r0 = float(np.interp(0.0, prof[:, 0], prof[:, 1]))
            for z, r in prof:
                if r < 0.95 * r0 and z > 0.02:
                    z_top = min(z_top, float(z))
                    break
            r1 = float(np.interp(z_top, prof[:, 0], prof[:, 1]))
            return Cone(0.0, r0, z_top, r1, name=name), float(height or prof[-1, 0])
        h = float(height or 0.15)
        return Cone(0.0, radius, h, radius, name=name), h

    def _wrap(self, radius, obj=None, profile=None, height=None, h=None, tilt_deg=None, thumb="body",
              fingers=LONG, thumb_az=-145.0, thumb_z=None, table_clear=None, rim_clear=None, approach_deg=None,
              shoulder_az_offset=None, plan_kw=None, **recipe) -> HandShape:
        from hoigenbench.validation.grasp_wrap import cached_plan
        if thumb not in ("body", "natural"):
            raise NotImplementedError(f"wrap thumb={thumb!r}: only the C-approach 'body' thumb is implemented")
        cone, height = self._cone(radius, obj, profile, height)
        is_open = obj is not None and "interior_profile" in (obj.extra or {}) and "neck_radius" not in (obj.extra or {})
        short = height < 0.12
        if h is None:
            h = float(np.clip(0.75 * height, 0.04, 0.06)) if short else 0.055
        if tilt_deg is None:
            tilt_deg = 15.0 if short else 20.0
        if thumb_z is None:
            thumb_z = (h - 0.005, min(h + 0.025, cone.z1 - 0.012)) if short else (h + 0.005, h + 0.065)
        kw = dict(h_palm=float(h), tilt_deg=float(tilt_deg), thumb_az_deg=float(thumb_az), az_tol_deg=5.0 if short else 10.0,
                  w_thumb_az=1.0, thumb_z=tuple(float(x) for x in thumb_z), thumb_flex_min_deg=30.0,
                  thumb_opp_min_deg=2.0, table_clear=0.015 if table_clear is None else float(table_clear),
                  rim_clear=(0.012 if (is_open or short) else 0.0) if rim_clear is None else float(rim_clear),
                  pre_thumb="c")
        fingers = tuple(fingers)
        if fingers != LONG:
            kw["wrap_fingers"] = fingers
        kw.update(plan_kw or {})
        subject, body = self._subject_body()
        plan = cached_plan(subject, body, cone, side=SIDE[self.side], **kw)
        o = dict(WRAP_RECIPE)
        if "index" not in fingers:
            o["index_squeeze"] = 0.0              # a passenger index: no squeeze (an index press at the rim tips a
        o.update({k: v for k, v in recipe.items() if k in WRAP_RECIPE})   # free cup: cup_of_water)
        if approach_deg is not None:
            o["approach_deg"] = float(approach_deg)
        o.update(h=float(h), tilt_deg=float(tilt_deg), fingers=fingers, plan_kw=kw, height=height,
                 cone=(cone.z0, cone.r0, cone.z1, cone.r1))
        q_closed = {k: float(v) for k, v in plan.q_closed.items() if k in self.lo}
        q_pre = {k: float(plan.q_pre[k]) for k in q_closed}
        q_open = {k: (0.3 * v if ((k.endswith("_mcp_flex") or k.endswith("_curl")) and "thumb" not in k) else v)
                  for k, v in q_pre.items()}
        sq = float(o["squeeze"])
        q_sq = {}
        for k, v in q_closed.items():
            s = sq * (o["thumb_squeeze"] if "thumb" in k else (o["index_squeeze"] if "_index_" in k else 1.0))
            if k.endswith("_curl"):
                v = v + 1.5 * s
            elif k.endswith("_mcp_flex") or k.endswith("thumb_ip_flex"):
                v = v + s
            elif k.endswith("thumb_cmc_flex"):
                v = v + 0.5 * s
            q_sq[k] = v
        f_local = np.array([-1.0, 0.0, 0.0]) if self.side == "R" else np.array([1.0, 0.0, 0.0])
        ad = math.radians(o["approach_deg"])
        appr = math.cos(ad) * np.array([0.0, 0.0, -1.0]) + math.sin(ad) * f_local
        chans = self._channels(("thumb",) + tuple(f for f in LONG if f in fingers or f == "index"))
        idle = self._channels(tuple(f for f in LONG if f not in fingers and f != "index"))
        eff = {f"{self.side}_{f}": WRAP_EFFORTS[f] for f in ("thumb", *LONG)}
        eff[f"{self.side}_thumb_hold"] = WRAP_EFFORTS["thumb_hold"]
        if "index" not in fingers:
            eff[f"{self.side}_index"] = 0.04         # the light passenger index of the validated recipe
        hs = HandShape("wrap", self.side, radius, o, chans, idle, appr / np.linalg.norm(appr), q_open=q_open,
                       q_pre=q_pre, q_closed=q_closed, q_squeezed=q_sq, efforts=eff, lo=dict(self.lo), hi=dict(self.hi),
                       T_obj=(np.asarray(plan.T_hand[0], float), np.asarray(plan.T_hand[1], float)),
                       plan_report=plan.report)
        hs.shoulder_az_offset = (45.0 if self.side == "R" else -45.0) if shoulder_az_offset is None else float(shoulder_az_offset)
        return hs

    # -- tripod / pad pinch -------------------------------------------------------------------------------------------
    def _pad(self, kind, radius, h=0.011, preload=None, squeeze_m=0.004, squeeze=0.2, gtype=None,
             shoulder_az_offset=0.0, **kw) -> HandShape:
        G = _grasping(self.info)
        gt = 14 if kind == "tripod" else int(gtype or 24)
        shape_kw = {k: v for k, v in kw.items() if k in ("roll", "axis_tilt_deg", "axis_tilt_dir_deg", "variant",
                                                         "cap_pin", "thumb_squeeze")}
        frame_kw = {k: v for k, v in kw.items() if k in ("axis_tilt_deg", "axis_tilt_dir_deg", "variant", "cap_pin")}
        S = self.side
        if gt == 14:
            pl = tuple(preload) if preload is not None else (0.004, 0.004)
            closed = G.shape(14, S, radius, close=1.0, h=h, preload=pl, **shape_kw)
            sq = G.shape(14, S, radius, close=1.0, h=h, preload=(pl[0] + squeeze_m, pl[1] + squeeze_m), **shape_kw)
            tab = [(float(c), G.shape(14, S, radius, close=float(c), h=h, preload=pl, **shape_kw))
                   for c in (0.0, 0.25, 0.5, 0.75)] + [(1.0, closed)]
            fingers = ("thumb", "index", "middle")
        else:
            closed = G.shape(gt, S, radius, close=1.0, h=h, **shape_kw)
            sq = G.shape(gt, S, radius, close=1.0, h=h, squeeze=float(squeeze), **shape_kw)
            tab = [(float(c), G.shape(gt, S, radius, close=float(c), h=h, **shape_kw)) for c in (0.0, 0.25, 0.5, 0.75)] \
                + [(1.0, closed)]
            fingers = ("thumb", "index") if gt in (24, 9, 33) else ("thumb", "index", "middle")
        q_pre = {k: float(v) for k, v in tab[0][1].items() if k in self.lo}
        keys = list(q_pre)
        tab = [(c, {k: float(q.get(k, q_pre[k])) for k in keys}) for c, q in tab]
        q_closed = tab[-1][1]
        q_sq = {k: float(sq.get(k, q_closed[k])) for k in keys}
        q_open = {k: (0.5 * v if ((k.endswith("_mcp_flex") or k.endswith("_curl")) and any(f"_{f}_" in k for f in fingers[1:]))
                      else v) for k, v in q_pre.items()}
        # approach: down the object's axis; fixed in the hand frame (from the frame at az 0 on an upright object)
        ap = G.approach(gt, S, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), radius, region=(h, 0.0), standoff=0.0, **frame_kw)
        appr = np.asarray(ap.R, float).T @ np.array([0.0, 0.0, -1.0])
        o = dict(gtype=gt, h=float(h), preload=preload, squeeze_m=squeeze_m, frame_kw=frame_kw, _table=tab)
        if gt == 14:
            rkw = {k: v for k, v in shape_kw.items() if k != "roll"}

            def _roll_fn(r: float, pl=pl, rkw=rkw):
                c = G.shape(14, S, radius, close=1.0, h=h, preload=pl, roll=r, **rkw)
                q2 = G.shape(14, S, radius, close=1.0, h=h, preload=(pl[0] + squeeze_m, pl[1] + squeeze_m), roll=r, **rkw)
                return ({k: float(v) for k, v in c.items()}, {k: float(v) for k, v in q2.items()})
            o["_roll_fn"] = _roll_fn
        idle = self._channels(tuple(f for f in LONG if f not in fingers))
        eff = {f"{S}_{f}": (0.3 if f in fingers else 0.05) for f in FINGERS}
        hs = HandShape(kind, S, radius, o, self._channels(fingers), idle, appr, q_open=q_open, q_pre=q_pre,
                       q_closed=q_closed, q_squeezed=q_sq, efforts=eff, lo=dict(self.lo), hi=dict(self.hi))
        hs.shoulder_az_offset = float(shoulder_az_offset)
        return hs

    # -- the hand as it is ---------------------------------------------------------------------------------------------
    def measured(self, obs: dict) -> dict[str, float]:
        """Current hand actuator values from obs (joint angles; tendon lengths for *_curl)."""
        names = self.info["actuator_names"]
        jn = {n: i for i, n in enumerate(self.info["joint_names"])}
        tn = {n: i for i, n in enumerate(self.info["tendon_actuators"])}
        out = {}
        for a in self.info["actuators"]:
            n = a["name"]
            if not n.startswith(self.prefix) or "_".join(n.split("_")[1:2]) not in ("thumb", "index", "middle", "ring", "little"):
                continue
            out[n] = float(obs["tendon_length"][tn[n]]) if a["kind"] == "tendon" else float(obs["qpos"][jn[a["target"]]])
        return out

    def aperture_m(self, q: dict[str, float]) -> float:
        """Thumb-tip to index-tip distance (m) of the hand targets q on the private model (fingertip sites)."""
        k = self.kin
        q0 = k.d.qpos.copy()
        try:
            k.set_commanded(q)
            S = SIDE[self.side]
            return float(np.linalg.norm(k.site(f"{S}HandThumbEnd") - k.site(f"{S}HandIndexEnd")))
        finally:
            k.d.qpos[:] = q0
            k._fk()

    def a_for_width(self, shape: HandShape, width: float, lo: float = -1.0, hi: float = 0.0) -> float:
        """The aperture a in [lo, hi] whose thumb-index width is closest to `width` (bisection; the width shrinks as
        a grows), e.g. the MGA (motion.mga_width(size))."""
        wl, wh = self.aperture_m(shape.at(lo)), self.aperture_m(shape.at(hi))
        if width >= wl:
            return lo
        if width <= wh:
            return hi
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            if self.aperture_m(shape.at(mid)) > width:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def relaxed(self) -> dict[str, float]:
        """A resting, slightly curled hand (what the hand does when it is not in use): this body's own initial hand
        posture (info["init_targets"], the hand resting on the thigh), every joint kept 6 deg inside its range."""
        init = dict(zip(self.info["actuator_names"], np.asarray(self.info["init_targets"], float)))
        m = math.radians(END_MARGIN_DEG)
        out = {}
        for n in self.names:
            v = init[n]
            if not n.endswith("_curl"):
                v = float(np.clip(v, self.lo[n] + m, self.hi[n] - m))
            out[n] = float(v)
        return out
