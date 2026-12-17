"""Temporary stand-ins for the library's layers (motion.PoseTrack / bell, SceneModel._describe, HandModel /
HandShape "wrap"), with the stubs' exact signatures, so the skills run in physics before those modules are implemented.

HARNESS ONLY: the skills import hoigenbench.skills.{kin,motion,hand,scene}; `install(ctx)` swaps in what is still a
stub (each piece is used only while the library's raises NotImplementedError) and reports which. Kin is the library's.
Conventions (2026-11-13): HandShape.at(a): -1 open, 0 preshape, 1 contact, a > 1 a FRACTION of the
shape's squeeze vector (2 = full squeeze); staging inside at() (fingers by 0.4, thumb from 0.5, the cup_of_water
wrap schedule); wrist_for returns the CONTACT pose; approach_dir_local = the C direction (40 deg toward the fingers).

The wrap postures are grasp_wrap.plan_wrap solutions on the SMPL-X v3 right hand saved by the ADL de-risk: the 3-finger cup wrap (index out) and the bottle wrap; the left hand uses the
mirror image (plan_wrap solves the right hand only; joint angles are anatomical, so they carry over).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from hoigenbench.skills import motion as SM
from hoigenbench.skills.hand import HandModel, HandShape
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ex, level, quat_mat, rv
from hoigenbench.skills.scene import ObjectView, SceneModel

REPO = Path(__file__).resolve().parents[4]
PLANS = REPO / "results" / "adl" / "derisk" / "wrap" / "plans"
END_MARGIN_DEG = 6.0
S_MIRROR = np.diag([-1.0, 1.0, 1.0])


# ---- motion ---------------------------------------------------------------------------------------------------------
_BELL = {}


def bell(u: float, tpv: float = 0.38, a: float = 3.0) -> float:
    """Asymmetric transport profile 0 -> 1 with peak speed at u = tpv: speed ~ u^p (1-u)^q, p/(p+q) = tpv, p+q = 4
    (the minimum-jerk speed is u^2 (1-u)^2), integrated and tabulated once."""
    key = round(tpv, 4)
    if key not in _BELL:
        p, q = 4.0 * tpv, 4.0 * (1.0 - tpv)
        x = np.linspace(0, 1, 2001)
        v = x ** p * (1 - x) ** q
        c = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(x))])
        _BELL[key] = (x, c / c[-1])
    x, c = _BELL[key]
    return float(np.interp(min(max(u, 0.0), 1.0), x, c))


class PoseTrackSI:
    """motion.PoseTrack with the stub's interface: overlapping segments summed as displacements (positions) and
    composed rotations (later segments on the left)."""

    def __init__(self, p0, R0):
        self.p0, self.R0 = np.array(p0, float), np.array(R0, float)
        self.segments: list[SM.Segment] = []
        self._p_end, self._R_end = self.p0.copy(), self.R0.copy()

    def add(self, t0: float, T: float, p=None, R=None, label: str = "", profile: str = "minjerk") -> float:
        p = self._p_end if p is None else np.asarray(p, float)
        R = self._R_end if R is None else np.asarray(R, float)
        self.segments.append(SM.Segment(float(t0), max(float(T), 1e-3), p - self._p_end, rv(R @ self._R_end.T), label, profile))
        self._p_end, self._R_end = p.copy(), R.copy()
        return float(t0) + max(float(T), 1e-3)

    @staticmethod
    def _s(seg, t):
        u = (t - seg.t0) / seg.T
        return bell(u) if seg.profile == "bell" else SM.minjerk(u)

    def at(self, t: float):
        p, R = self.p0.copy(), self.R0.copy()
        for sg in self.segments:
            s = self._s(sg, t)
            if s <= 0.0:
                continue
            p += s * sg.dp
            if sg.dR is not None and np.any(sg.dR):
                R = ex(s * sg.dR) @ R
        return p, R

    def speed(self, t: float, dt: float = 1 / 60) -> float:
        return float(np.linalg.norm(self.at(t + dt)[0] - self.at(t)[0]) / dt)

    @property
    def p_end(self):
        return self._p_end

    @property
    def R_end(self):
        return self._R_end

    @property
    def t_end(self) -> float:
        return max((s.t1 for s in self.segments), default=0.0)

    def shift_goal(self, dp, from_t: float, T: float) -> None:
        dp = np.asarray(dp, float)
        self.segments.append(SM.Segment(float(from_t), max(float(T), 1e-3), dp, np.zeros(3), "shift", "minjerk"))
        self._p_end = self._p_end + dp


# ---- scene ----------------------------------------------------------------------------------------------------------
class SceneSI(SceneModel):
    def _describe(self, name: str) -> ObjectView:
        c = (self.constants.get("objects") or {}).get(name, {})
        mass = float(c.get("mass", 0.1))
        if "rim_z" in c and "outer_radius" in c:                     # cup / glass: tapered wall
            prof_in = c.get("interior_profile") or [[0.0, c["outer_radius"]], [c["rim_z"], c["outer_radius"]]]
            wall = float(c["outer_radius"]) - float(prof_in[-1][1])
            prof = np.array([[0.0, float(prof_in[0][1]) + wall], [float(c["rim_z"]), float(c["outer_radius"])]])
            return ObjectView(name, "cylinder", mass, float(c["rim_z"]), prof, extra=dict(c))
        if "body_radius" in c:                                       # bottle: body, then the neck
            r, hb = float(c["body_radius"]), float(c.get("body_height", c.get("shoulder_z", 0.15)))
            top = float(c.get("mouth_z", hb + 0.05))
            rn = float(c.get("neck_radius", 0.5 * r))
            prof = np.array([[0.0, r], [hb, r], [hb + 0.02, rn], [top, rn]])
            return ObjectView(name, "cylinder", mass, top, prof, extra=dict(c))
        r = float(c.get("radius", c.get("outer_radius", 0.02)))
        h = float(c.get("height", 0.02))
        return ObjectView(name, c.get("kind", "unknown"), mass, h, np.array([[0.0, r], [h, r]]), extra=dict(c))


# ---- hand -----------------------------------------------------------------------------------------------------------
def _load_plan(path: Path) -> dict:
    js = json.loads(Path(path).read_text())
    from scipy.spatial.transform import Rotation
    R = Rotation.from_quat(np.array(js["hand_quat_wxyz"])[[1, 2, 3, 0]]).as_matrix()
    return {"p": np.array(js["hand_pos"], float), "R": R, "q_closed": dict(js["q_closed"]), "q_pre": dict(js["q_pre"]),
            "kw": js.get("kw", {}), "cone": js.get("cone", {}), "report": js.get("report", {})}


class WrapShapeSI(HandShape):
    """The C-approach wrap of a plan_wrap solution as one aperture scalar (cup_of_water.wrap_shape's schedule)."""

    def setup(self, info: dict, plan: dict, fingers: tuple, squeeze: float = 0.08, thumb_squeeze: float = 0.5,
              index_squeeze: float | None = None, fingers_by: float = 0.4, thumb_from: float = 0.5,
              approach_deg: float = 40.0, az_offset_deg: float = 47.0):
        s = self.side
        self.info = info
        self.plan = plan
        pre = f"{s}_"
        conv = (lambda k: k) if s == "R" else (lambda k: "L_" + k[2:])
        self.q_closed = {conv(k): float(v) for k, v in plan["q_closed"].items()}
        self.q_pre = {conv(k): float(v) for k, v in plan["q_pre"].items()}
        names = list(info["actuator_names"])
        rng = np.asarray(info["actuator_ranges"], float)
        self.rng = {n: rng[names.index(n)] for n in self.q_closed if n in names}
        jn = list(info["joint_names"])
        jr = np.asarray(info["joint_ranges"], float)
        self.jrng = {n: jr[jn.index(n)] for n in self.q_closed if n in jn}
        self.fingers = tuple(fingers)
        self.sq = squeeze
        self.thumb_squeeze = thumb_squeeze
        self.index_squeeze = (0.0 if "index" not in fingers else 1.0) if index_squeeze is None else index_squeeze
        self.fingers_by, self.thumb_from = fingers_by, thumb_from
        self.channels = (f"{s}_thumb",) + tuple(f"{s}_{f}" for f in fingers)
        self.idle = tuple(f"{s}_{f}" for f in ("index", "middle", "ring", "little") if f not in fingers)
        a = math.radians(approach_deg)
        fx = -1.0 if s == "R" else 1.0
        self.approach_dir_local = np.array([math.sin(a) * fx, 0.0, -math.cos(a)])
        self.az_offset = az_offset_deg
        self.options = dict(self.options, fingers=self.fingers, plan_kw=plan.get("kw"))
        # the open hand (a = -1): the long fingers at 35 % of their preshape flexion
        self.q_open = {k: (0.35 * v if (k.endswith("_mcp_flex") or k.endswith("_curl")) and "thumb" not in k else v)
                       for k, v in self.q_pre.items()}
        return self

    def _clip(self, n: str, q: float) -> float:
        if n.endswith("_curl") or n not in self.rng:
            return float(q)
        lo, hi = self.rng[n]
        m = math.radians(END_MARGIN_DEG)
        return float(min(max(q, lo + m), hi - m))

    def at(self, a: float) -> dict[str, float]:
        a = float(a)
        if a <= 0.0:
            w = min(1.0, -a)
            return {k: self.q_pre[k] + w * (self.q_open[k] - self.q_pre[k]) for k in self.q_pre}
        close = min(a, 1.0)
        fb = max(self.fingers_by, 1e-3)
        s_f = SM.minjerk(close / fb)
        u_t = max(0.0, (close - self.thumb_from) / max(1.0 - self.thumb_from, 1e-3))
        s_t = SM.minjerk(u_t)
        sqf = max(0.0, a - 1.0) * self.sq
        out = {}
        for n, q1 in self.q_closed.items():
            q0 = self.q_pre[n]
            thumb = "thumb" in n
            q = q0 + (s_t if thumb else s_f) * (q1 - q0)
            sq = sqf * (self.thumb_squeeze if thumb else (self.index_squeeze if "_index_" in n else 1.0))
            if not thumb and "_index_" not in n and n.split("_")[1] not in self.fingers:
                sq = 0.0
            if n.endswith("_curl"):
                q += 1.5 * sq
            elif n.endswith("_mcp_flex") or n.endswith("thumb_ip_flex"):
                q += sq
            elif n.endswith("thumb_cmc_flex"):
                q += 0.5 * sq
            out[n] = self._clip(n, q)
        return out

    def thumb_ok(self, q: dict[str, float]) -> tuple[bool, list]:
        """Every thumb joint >= 6 deg inside its range (the model's own limits; the stand-in's comfort rule)."""
        viol = []
        for n, (lo, hi) in self.jrng.items():
            if "thumb" not in n or n not in q:
                continue
            m = math.degrees(min(q[n] - lo, hi - q[n]))
            if m < END_MARGIN_DEG:
                viol.append((n, round(math.degrees(q[n]), 1), round(m, 1)))
        return (not viol), viol

    def wrist_for(self, obj, region=(0.05, 0.0), standoff: float = 0.0):
        h, az = region if region is not None else (None, None)
        p_c, R_c = self.plan["p"], self.plan["R"]
        if self.side == "L":
            p_c, R_c = S_MIRROR @ p_c, S_MIRROR @ R_c @ S_MIRROR
        if az is None:
            az = self.auto_azimuth(obj)
        R_up = level(quat_mat(obj.quat))
        rot = 0.0 if self.side == "R" else 180.0
        Rz = ex([0.0, 0.0, math.radians(az - rot)])
        p = np.asarray(obj.pos, float) + R_up @ (Rz @ p_c)
        R = R_up @ Rz @ R_c
        if standoff:
            p = p - standoff * (R @ self.approach_dir_local)
        return Pose(p, R)

    def auto_azimuth(self, obj) -> float:
        """The palm's contact azimuth (deg from world +x): the direction toward the side's shoulder, turned
        az_offset_deg outward (right: counter-clockwise), the de-risk's least-intrusion azimuth for the cup."""
        sh = self.shoulder
        d = np.asarray(sh, float) - np.asarray(obj.pos, float)
        az_sh = math.degrees(math.atan2(d[1], d[0]))
        return az_sh + (self.az_offset if self.side == "R" else -self.az_offset)


class HandModelSI(HandModel):
    def __init__(self, info: dict, side: str, shoulder=None):
        super().__init__(info, side)
        self.shoulder = np.zeros(3) if shoulder is None else np.asarray(shoulder, float)

    def shape(self, kind: str, radius: float, **options) -> HandShape:
        if kind != "wrap":
            raise NotImplementedError(f"stand-in HandModel.shape: only 'wrap' ({kind!r} asked)")
        fingers = tuple(options.get("fingers", ("index", "middle", "ring", "little")))
        plan_file = options.get("plan")
        if plan_file is None:
            plan_file = PLANS / ("cup_h45_t20_3f.json" if len(fingers) == 3 else "bottle_h55_t20.json")
        plan = _load_plan(plan_file)
        hs = WrapShapeSI(kind="wrap", side=self.side, radius=float(radius), options=dict(options))
        hs.shoulder = self.shoulder
        kw = {k: options[k] for k in ("squeeze", "thumb_squeeze", "index_squeeze", "fingers_by", "thumb_from",
                                      "approach_deg", "az_offset_deg") if k in options}
        return hs.setup(self.info, plan, fingers, **kw)

    def relaxed(self) -> dict[str, float]:
        names = list(self.info["actuator_names"])
        init = np.asarray(self.info["init_targets"], float)
        return {n: float(init[i]) for i, n in enumerate(names) if n.startswith(self.prefix)
                and n.split("_")[1] in ("thumb", "index", "middle", "ring", "little")}

    def aperture_m(self, q) -> float | None:
        return None


# ---- install ----------------------------------------------------------------------------------------------------------
def _is_stub(fn) -> bool:
    try:
        fn()
        return False
    except NotImplementedError:
        return True
    except Exception:
        return False


def install(info: dict, obs: dict):
    """Build (scene, kin, hands) for a SkillContext with the library's modules where they work and the stand-ins elsewhere;
    patches hoigenbench.skills.motion.PoseTrack / bell while the library's are stubs. Returns (scene, kin, hands, report)."""
    from hoigenbench.skills.kin import Kin
    rep = {}
    if _is_stub(lambda: SM.PoseTrack(np.zeros(3), np.eye(3)).add(0.0, 1.0, p=np.ones(3))):
        SM.PoseTrack = PoseTrackSI
        rep["motion.PoseTrack"] = "stand-in"
    else:
        rep["motion.PoseTrack"] = "A"
    if _is_stub(lambda: SM.bell(0.5)):
        SM.bell = bell
        rep["motion.bell"] = "stand-in"
    else:
        rep["motion.bell"] = "A"
    try:
        scene = SceneModel(info)
        rep["scene"] = "A"
    except NotImplementedError:
        scene = SceneSI(info)
        rep["scene"] = "stand-in"
    scene.update(obs)
    kin = Kin(info)
    rep["kin"] = "A"
    kin.sync(obs["mj_qpos"])
    hands = {}
    for s in ("L", "R"):
        if hasattr(HandModel, "_wrap"):                  # the library's implementation exists
            hands[s] = HandModel(info, s)
            rep[f"hand.{s}"] = "A"
        else:
            hands[s] = HandModelSI(info, s, shoulder=kin.shoulder(s))
            rep[f"hand.{s}"] = "stand-in"
    return scene, kin, hands, rep
