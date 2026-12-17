"""Generic screw thread (2026-11-14): a threaded part (a bulb, a lid, a cap, a screw, a knob) that
screws into or onto a threaded base (a lamp socket, a jar neck, a bottle neck, a tapped hole), driven ONLY by contact
forces on the part, with a capture window and no glue. The same principles as threaded_bottle's thread (bottle.py:
cap twist and thread catch), made reusable. Rigs: hoigenbench/validation/thread_rig.py, results/physics/thread/.

How it works (one mechanism = one threaded seat in a base body, any number of candidate parts):
  * A FOLLOWER body hangs from the base body at the SEAT frame (the pose the part's frame has when fully screwed in; its
    +z is the outward thread axis) on a hinge + a slide along the axis, coupled by a joint equality slide = p / (2 pi) x
    hinge (p = pitch). The hinge angle phi is the UNSCREW angle: 0 = seated (a hard limit: no over-tightening), phi_eng =
    2 pi x turns at the thread start, where the part rests on the base before the threads meet (h_start = p x turns
    above the seat).
  * ENGAGED: the part (a free body, built by any builder) is welded to the follower; contact forces on the part turn and
    push it, and through the weld the follower's helix. Thread friction is the hinge's dry friction (frictionloss):
    `running` along the thread, rising linearly to `seat_torque` over the last `seat_deg` before the seat (the preload
    of a tightened thread: the same torque to tighten into the seat and to break it loose), plus viscous `damping`.
    The base colliders that would overlap the screwed-in part (the bore, the thread-start ledge, a neck) are switched
    off while a part is engaged (`toggle_geoms`). Unscrewed to phi_eng, the weld lets go and the part is free.
  * DISENGAGED: a free part resting on the thread start (aligned within `catch.tilt_deg` / `catch.offset`, within
    `catch.dh` of h_start) and pressed on it along the axis with >= `catch.press_N` (contact forces between the part and
    the base, low-pass 10 ms; its weight counts) that is TURNED in the screwing direction by >= `catch.angle_deg`
    catches the thread: the follower is set to that point of the thread (phi_eng - the turn) with the part's angular
    velocity and the weld takes the part's actual pose relative to the follower (no snap), eased coaxial over 0.25 s.
  * Coast stop: an engaged part that nothing drives (no contact force on it, no applied wrench in the last step) stops
    (the follower's armature is a numerical aid, as in the bottle: a real part stops at once under thread friction).
The part must rest on something at the thread start while disengaged: the base builder provides that support (e.g.
`ledge_ring_geoms` below for a socket, or a neck's rim for a lid) and lists it in toggle_geoms.

Use (in the BASE object's builder):
    from hoigenbench.sim.objects import thread as T
    spec = T.ThreadSpec(name="lamp_socket", base="lamp", base_entity="lamp", parts=["bulb_old", "bulb_new"],
                        seat_pos=(0, 0, 0.198), preset="E26", engaged="bulb_old",
                        toggle_geoms=["lamp_ledge_", "lamp_bore_"])
    tp = T.build(spec)
    # put tp.follower_xml inside the base body's XML (as a child of <body name="lamp">), and return
    ObjectParts(..., equality=... + tp.equality_xml, hooks=[...] + tp.hooks,
                constants={"lamp": {..., "thread": tp.info}}, init_qpos={**..., **tp.init_qpos})
The parts are other scene items (e.g. grasp_object bulbs); a part engaged at the start is moved onto the seat at reset.
Each part must DECLARE principal moments of inertia >= INERTIA_MIN (1e-5 kg m^2) in its own MJCF (checked at bind):
MuJoCo's weld carries torque in proportion to the part's inertia, and a 3 g screw spun in its weld; a light part's
builder calls floor_part_inertia(parts, body) (threaded_bottle's cap declares the same floor).
Logged (obs / log extra): <name>_thread_engaged (0/1), <name>_thread_angle (phi, rad), <name>_thread_h (the part's
axial height above the seat when engaged: p phi / 2 pi), <name>_thread_part (index into parts, -1 when free).
Audit: the welds are named "<base_entity>_<name>_weld_<part>", so the classified audit counts the parts as the base
object's parts (an object-internal mechanism), and the hook comes from hoigenbench.sim.objects (the hook rule).

Presets (THREADS; every value labelled in SOURCES): E26 lamp cap / lampholder, GPI / SPI continuous-thread closures
(neck size x 400 / 410 / 415 finish), ISO metric M3-M6 coarse, UNC #6-32 / #8-32 / #10-24 machine screws.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import Hook
from ._geom import f, fv, quat_conj, quat_mul, quat_to_mat, quat_z, twist_angle_z, wrap_pi

INCH = 0.0254
NM_PER_INLB = 0.112985

# ---- presets -------------------------------------------------------------------------------------------------------
# pitch m, turns (thread start -> seat), seat_torque N m (to tighten into / break loose from the seat), seat_deg (over
# which the friction rises to seat_torque), running N m (friction along the thread), damping N m s/rad, radius m (the
# thread's major radius, for constants / planners). Labels in SOURCES.
THREADS: dict[str, dict[str, float]] = {
    "E26": {"pitch": INCH / 7, "turns": 2.75, "radius": 0.013, "seat_torque": 0.30, "seat_deg": 30.0, "running": 0.02,
            "damping": 0.001},
    "E12": {"pitch": 0.0026, "turns": 2.5, "radius": 0.006, "seat_torque": 0.15, "seat_deg": 30.0, "running": 0.01,
            "damping": 0.0005},
    "M3": {"pitch": 0.0005, "turns": 8.0, "radius": 0.0015, "seat_torque": 0.5, "seat_deg": 30.0, "running": 0.01,
           "damping": 0.0002},
    "M4": {"pitch": 0.0007, "turns": 8.0, "radius": 0.002, "seat_torque": 1.0, "seat_deg": 30.0, "running": 0.02,
           "damping": 0.0002},
    "M5": {"pitch": 0.0008, "turns": 8.0, "radius": 0.0025, "seat_torque": 1.5, "seat_deg": 30.0, "running": 0.03,
           "damping": 0.0002},
    "M6": {"pitch": 0.0010, "turns": 8.0, "radius": 0.003, "seat_torque": 2.5, "seat_deg": 30.0, "running": 0.04,
           "damping": 0.0002},
    "#6-32": {"pitch": INCH / 32, "turns": 8.0, "radius": 0.00176, "seat_torque": 0.6, "seat_deg": 30.0,
              "running": 0.01, "damping": 0.0002},
    "#8-32": {"pitch": INCH / 32, "turns": 8.0, "radius": 0.00208, "seat_torque": 1.0, "seat_deg": 30.0,
              "running": 0.02, "damping": 0.0002},
    "#10-24": {"pitch": INCH / 24, "turns": 8.0, "radius": 0.00241, "seat_torque": 1.5, "seat_deg": 30.0,
               "running": 0.03, "damping": 0.0002},
}
# GPI / SPI continuous-thread closures: "<neck mm>-<finish>", finish 400 / 410 / 415 = 1 / 1.5 / 2 turns of thread.
GPI_TPI = {18: 8, 20: 8, 22: 8, 24: 8, 28: 6, 30: 6, 33: 6, 38: 6, 43: 6, 45: 6, 48: 6, 53: 6, 58: 6, 63: 6, 66: 6,
           70: 6, 83: 5, 89: 5, 100: 5, 110: 5, 120: 5}
GPI_TURNS = {400: 1.0, 410: 1.5, 415: 2.0}
for _d, _tpi in GPI_TPI.items():
    for _fin, _turns in GPI_TURNS.items():
        _app = 0.5 * _d * NM_PER_INLB              # application torque rule of thumb: half the diameter (mm) in in-lb
        THREADS[f"GPI-{_d}-{_fin}"] = {"pitch": INCH / _tpi, "turns": _turns, "radius": 0.0005 * _d,
                                       "seat_torque": round(0.6 * _app, 4), "seat_deg": 30.0,
                                       "running": round(0.05 * _app, 4), "damping": 0.002,
                                       "application_torque": round(_app, 4)}
SOURCES: dict[str, str] = {
    "E26": ("pitch 1/7 in = 3.6286 mm, major diameter 26 mm (ANSI C81.61 / IEC 60061-1 sheet 7004-21A, via Wikipedia "
            "'Edison screw' [V-cit]); turns 2.75 (thread start to seat) ESTIMATE (no published engagement length "
            "read); seat_torque 0.30 N m ESTIMATE (IEC 60238 Tables 7-8 give insertion / removal torques but the values "
            "were not readable [U]); running 0.02 N m ESTIMATE"),
    "E12": "pitch 2.6 mm (IEC 60061-1 7004-28, via Wikipedia [V-cit]); turns, torques ESTIMATES",
    "M3-M6": ("ISO 261 / 262 coarse pitches 0.5 / 0.7 / 0.8 / 1.0 mm [standard]; turns 8 DESIGN (engagement ~ 1.5-2 "
              "diameters); seat_torque ESTIMATE (hand-screwdriver tight into a zinc / brass part, below the steel "
              "class-8.8 tightening torques); running ESTIMATE"),
    "UNC": "ASME B1.1: #6-32, #8-32 (32 TPI), #10-24 (24 TPI) [standard]; turns DESIGN; torques ESTIMATES",
    "GPI": ("threads per inch by neck size: 18-24 mm 8 TPI, 28-70 mm 6 TPI, 83-120 mm 5 TPI (GPI / SPI finish table, "
            "ebottles.com 'Guide for fitting closures on bottles' [V-vendor]); 400 / 410 / 415 finish = 1 / 1.5 / 2 "
            "turns of thread (containerandpackaging.com 'How to measure bottle openings' [V-vendor]); application "
            "torque ~ half the closure diameter in mm, in in-lb, and removal torque 40-80 % of it (Phoenix Packaging "
            "torque guide [V-vendor]; Enercon: 38 mm 18-20 in-lb, 53 mm 25-26 in-lb [V-cit]); seat_torque = 0.6 x the "
            "application torque (the middle of 40-80 %: a closure reclosed by machine; a hand-reclosed cap may be "
            "lower, U); running = 0.05 x application ESTIMATE"),
    "catch": ("capture window as threaded_bottle neck v3 (design values): offset 2 mm, tilt 8 deg, -2 / +1 mm around the "
              "thread start, a >= 8 deg turn in the screwing direction while pressed with >= 0.1 N"),
}
CATCH_DEFAULTS = {"offset": 0.002, "tilt_deg": 8.0, "dh_down": 0.002, "dh_up": 0.001, "angle_deg": 8.0,
                  "press_N": 0.1}
WELD_SOLREF, WELD_SOLIMP = "0.004 1", "0.98 0.998 0.001"
LIMIT_SOLREF, LIMIT_SOLIMP = "0.004 1", "0.99 0.999 0.001"
HELIX_SOLIMP = "0.9999 0.9999 0.001"
INERTIA_MIN = 1e-5          # kg m^2: the parts' declared inertia floor (threaded_bottle's cap_inertia_min; see ThreadSpec)


@dataclass
class ThreadSpec:
    name: str                                   # mechanism name (prefix of its bodies / joints / extra keys)
    base: str                                   # the body the thread is cut in (static or free)
    parts: list[str]                            # candidate threaded parts: free bodies (a freejoint) of other items
    seat_pos: tuple = (0.0, 0.0, 0.0)           # the seated part frame in the base body frame ...
    seat_quat: tuple = (1.0, 0.0, 0.0, 0.0)     # ... (its +z = the outward thread axis)
    base_entity: str | None = None              # the base object's entity name (default: base)
    preset: str | None = None                   # THREADS key; the explicit values below override it
    pitch: float | None = None
    turns: float | None = None
    seat_torque: float | None = None
    seat_deg: float | None = None
    running: float | None = None
    damping: float | None = None
    radius: float | None = None
    hand: str = "right"                         # "right" (screw in clockwise seen from outside) | "left"
    catch: dict = field(default_factory=dict)   # overrides of CATCH_DEFAULTS
    engaged: str | None = None                  # the part seated at the start (None: all free)
    toggle_geoms: list[str] = field(default_factory=list)   # base geom names or name prefixes off while engaged
    coast_stop: bool = True
    armature: float = 3e-4                      # follower hinge armature (numerical aid; the bottle's value)
    # Minimum principal moment of inertia (kg m^2) each part must DECLARE in its own MJCF (checked at bind: a part below
    # it is an error, nothing is changed at run time). Why: MuJoCo's weld is an acceleration-level soft constraint, so
    # the torque it carries per radian of twist scales with the part's inertia; on the rig a 3 g screw (~1e-8 kg m^2)
    # spun in its weld at 0.27-0.30 N m and never seated (results/physics/thread/README.md). 1e-5 is threaded_bottle's
    # cap_inertia_min (its 3 g cap declares it). A part's builder floors it with floor_part_inertia() below, so the
    # compiled scene and the policy's copy agree. None: no check.
    part_inertia_min: float | None = INERTIA_MIN

    def resolved(self) -> dict[str, Any]:
        base = dict(THREADS.get(self.preset or "", {}))
        if self.preset and not base:
            raise ValueError(f"thread preset {self.preset!r} unknown (have {sorted(THREADS)[:12]} ...)")
        for k in ("pitch", "turns", "seat_torque", "seat_deg", "running", "damping", "radius"):
            v = getattr(self, k)
            if v is not None:
                base[k] = float(v)
        miss = [k for k in ("pitch", "turns", "seat_torque", "running") if k not in base]
        if miss:
            raise ValueError(f"thread {self.name}: missing {miss} (give a preset or the values)")
        base.setdefault("seat_deg", 30.0)
        base.setdefault("damping", 0.001)
        base.setdefault("radius", None)
        if self.hand not in ("right", "left"):
            raise ValueError(f"thread {self.name}: hand must be 'right' or 'left'")
        if not self.parts:
            raise ValueError(f"thread {self.name}: no parts")
        if self.engaged is not None and self.engaged not in self.parts:
            raise ValueError(f"thread {self.name}: engaged part {self.engaged!r} not in parts")
        if base["running"] > base["seat_torque"]:
            raise ValueError(f"thread {self.name}: running torque above the seat torque")
        return base


@dataclass
class ThreadParts:
    follower_xml: str              # a child body of the base body (insert it inside <body name=base>)
    equality_xml: str              # the welds (one per part) and the helix
    hooks: list                    # [ThreadHook]
    info: dict                     # constants for policies / rubrics (axis, pitch, turns, h_start, torques, parts, ...)
    init_qpos: dict                # the follower's start (parked at the thread start when no part is engaged)


def build(spec: ThreadSpec) -> ThreadParts:
    r = spec.resolved()
    ent = spec.base_entity or spec.base
    k = r["pitch"] / (2 * math.pi)
    phi_eng = 2 * math.pi * r["turns"]
    fol, hinge, slide = f"{spec.name}_follower", f"{spec.name}_hinge", f"{spec.name}_slide"
    ax = "0 0 1" if spec.hand == "right" else "0 0 -1"
    follower = (
        f'<body name="{fol}" pos="{fv(spec.seat_pos)}" quat="{fv(spec.seat_quat)}">'
        f'<inertial pos="0 0 0" mass="0.0001" diaginertia="1e-9 1e-9 1e-9"/>'
        f'<joint name="{hinge}" type="hinge" axis="{ax}" limited="true" range="0 {f(phi_eng)}" '
        f'armature="{f(spec.armature)}" damping="{f(r["damping"])}" frictionloss="{f(r["seat_torque"])}" '
        f'solreflimit="{LIMIT_SOLREF}" solimplimit="{LIMIT_SOLIMP}" solreffriction="{LIMIT_SOLREF}" '
        f'solimpfriction="0.99 0.999 0.001"/>'
        f'<joint name="{slide}" type="slide" axis="0 0 1" armature="0.5"/></body>')
    welds = "".join(
        f'<weld name="{weld_name(ent, spec.name, p)}" body1="{fol}" body2="{p}" relpose="0 0 0 1 0 0 0" '
        f'active="{"true" if p == spec.engaged else "false"}" solref="{WELD_SOLREF}" solimp="{WELD_SOLIMP}"/>'
        for p in spec.parts)
    helix = (f'<joint name="{ent}_{spec.name}_helix" joint1="{slide}" joint2="{hinge}" polycoef="0 {f(k)} 0 0 0" '
             f'solref="{LIMIT_SOLREF}" solimp="{HELIX_SOLIMP}"/>')
    catch = {**CATCH_DEFAULTS, **(spec.catch or {})}
    info = {"mechanism": spec.name, "base": spec.base, "base_entity": ent, "parts": list(spec.parts),
            "seat_pos": [float(x) for x in spec.seat_pos], "seat_quat": [float(x) for x in spec.seat_quat],
            "axis_local": (quat_to_mat(np.asarray(spec.seat_quat, float)) @ np.array([0.0, 0.0, 1.0])).tolist(),
            "pitch": r["pitch"], "turns": r["turns"], "phi_eng": phi_eng, "h_start": k * phi_eng,
            "seat_torque": r["seat_torque"], "seat_deg": r["seat_deg"], "running": r["running"],
            "radius": r["radius"], "hand": spec.hand, "engaged_at_start": spec.engaged, "preset": spec.preset,
            "catch": catch, "sources": SOURCES.get(spec.preset or "", None) or _source_key(spec.preset),
            "part_inertia_min": spec.part_inertia_min,
            "part_inertia_note": ("each part declares principal inertia >= part_inertia_min in its own MJCF: a numerical "
                                  "necessity (MuJoCo's weld carries torque in proportion to the part's inertia; a 3 g "
                                  "screw spun in its weld; threaded_bottle's cap declares the same 1e-5 kg m^2)")}
    init = {} if spec.engaged else {hinge: [phi_eng], slide: [k * phi_eng]}
    hook = ThreadHook(spec, r, catch)
    return ThreadParts(follower_xml=follower, equality_xml=welds + helix, hooks=[hook], info=info, init_qpos=init)


def weld_name(base_entity: str, name: str, part: str) -> str:
    return f"{base_entity}_{name}_weld_{part}"


def _source_key(preset):
    if not preset:
        return None
    if preset.startswith("GPI"):
        return SOURCES["GPI"]
    if preset.startswith("M"):
        return SOURCES["M3-M6"]
    if preset.startswith("#"):
        return SOURCES["UNC"]
    return None


def ledge_ring_geoms(prefix: str, r_in: float, r_out: float, z: float, thickness: float = 0.0015, n: int = 16,
                     attr: str = "") -> list[str]:
    """A thread-start ledge for a female base (a socket, a tapped hole): a ring of n boxes in the base frame between
    radii r_in and r_out whose TOP face is at height z (put z = seat z + h_start), named <prefix>_<k>. A part whose
    bottom is wider than r_in rests on it while free; list the prefix in toggle_geoms (off while engaged)."""
    hw = r_out * math.tan(math.pi / n)
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n
        rm = 0.5 * (r_in + r_out)
        out.append(f'<geom name="{prefix}_{i}" type="box" size="{f((r_out - r_in) / 2)} {f(hw)} {f(thickness / 2)}" '
                   f'pos="{fv((rm * math.cos(a), rm * math.sin(a), z - thickness / 2))}" euler="0 0 {f(a)}" {attr}/>')
    return out


def floor_part_inertia(parts, body: str, floor: float = INERTIA_MIN):
    """In a PART's builder: the part's ObjectParts with an explicit <inertial> on `body` whose principal moments are at
    least `floor` (kg m^2), its mass, centre of mass and principal axes those MuJoCo computes from its geoms (the part
    is compiled alone to get them). Returns (new ObjectParts, {"floored": bool, "mass", "inertia_before", "inertia"}).
    A numerical necessity, not a physical change worth a policy's attention: MuJoCo's weld carries torque in proportion
    to the part's inertia (see ThreadSpec.part_inertia_min); threaded_bottle's 3 g cap declares the same floor."""
    import copy
    import re
    import mujoco
    m = mujoco.MjModel.from_xml_string(f'<mujoco><compiler angle="radian" autolimits="true"/><asset>{parts.assets}'
                                       f'</asset><worldbody>{parts.worldbody}</worldbody></mujoco>')
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    if b < 0:
        raise KeyError(f"floor_part_inertia: no body {body!r} in the part")
    I0 = np.asarray(m.body_inertia[b], float).copy()
    rep = {"floored": bool(I0.min() < floor), "mass": float(m.body_mass[b]), "inertia_before": I0.tolist()}
    if not rep["floored"]:
        rep["inertia"] = I0.tolist()
        return parts, rep
    I = np.maximum(I0, floor)
    rep["inertia"] = I.tolist()
    inertial = (f'<inertial pos="{fv(m.body_ipos[b])}" quat="{fv(m.body_iquat[b])}" mass="{f(m.body_mass[b])}" '
                f'diaginertia="{fv(I)}"/>')
    xml = parts.worldbody
    i0 = xml.find(f'<body name="{body}"')
    if i0 < 0:
        raise KeyError(f"floor_part_inertia: <body name={body!r}> not found in the part's XML")
    i1 = xml.index(">", i0) + 1
    head, rest = xml[:i1], xml[i1:]
    # drop an existing <inertial .../> that belongs to this body (the first element of its content)
    rest = re.sub(r'^(\s*(?:<freejoint[^>]*/>\s*|<joint[^>]*/>\s*)*)<inertial[^>]*/>', r'\1', rest, count=1)
    out = copy.copy(parts)
    out.worldbody = head + inertial + rest
    return out, rep


# ---- runtime ---------------------------------------------------------------------------------------------------------

class ThreadHook(Hook):
    RELEASE_EPS = math.radians(0.5)
    BLEND_S = 0.25

    def __init__(self, spec: ThreadSpec, r: dict, catch: dict):
        self.spec, self.r, self.catch = spec, r, catch
        self.name = spec.name
        self.ent = spec.base_entity or spec.base
        self.parts = list(spec.parts)
        self.k = r["pitch"] / (2 * math.pi)
        self.phi_eng = 2 * math.pi * r["turns"]
        self.h_start = self.k * self.phi_eng
        self.sgn = 1.0 if spec.hand == "right" else -1.0       # +1: screwing in = a negative turn about +z (CW)
        self.seat_rad = math.radians(r["seat_deg"])
        self.tilt_max = math.radians(catch["tilt_deg"])
        self.catch_angle = math.radians(catch["angle_deg"])
        self.engaged0 = spec.engaged
        self.n_engage = self.n_release = 0

    # -- setup
    def bind(self, model, data) -> None:
        import mujoco
        self.mj = mujoco
        nm = lambda t, n: mujoco.mj_name2id(model, t, n)
        self.b_base = nm(mujoco.mjtObj.mjOBJ_BODY, self.spec.base)
        self.b_fol = nm(mujoco.mjtObj.mjOBJ_BODY, f"{self.name}_follower")
        jh, js = nm(mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_hinge"), nm(mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_slide")
        if min(self.b_base, self.b_fol, jh, js) < 0:
            raise KeyError(f"thread {self.name}: follower / joints / base body not in the model")
        self.qh, self.qs = model.jnt_qposadr[jh], model.jnt_qposadr[js]
        self.vh, self.vs = model.jnt_dofadr[jh], model.jnt_dofadr[js]
        self.b_part, self.part_q, self.part_v, self.eq, self.part_geoms = [], [], [], [], []
        for p in self.parts:
            b = nm(mujoco.mjtObj.mjOBJ_BODY, p)
            j = model.body_jntadr[b] if b >= 0 else -1
            if b < 0 or j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                raise KeyError(f"thread {self.name}: part {p!r} must be a body with a freejoint")
            self.b_part.append(b)
            self.part_q.append(int(model.jnt_qposadr[j]))
            self.part_v.append(int(model.jnt_dofadr[j]))
            self.eq.append(nm(mujoco.mjtObj.mjOBJ_EQUALITY, weld_name(self.ent, self.name, p)))
            sub = self._subtree(model, b)
            self.part_geoms.append(np.array([g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in sub], int))
        imin = self.spec.part_inertia_min
        if imin:
            low = {p: float(np.min(model.body_inertia[b])) for p, b in zip(self.parts, self.b_part)
                   if float(np.min(model.body_inertia[b])) < imin * (1 - 1e-6)}
            if low:
                raise ValueError(
                    f"thread {self.name}: part(s) {low} declare principal inertia below {imin:g} kg m^2. MuJoCo's weld "
                    f"carries torque in proportion to the part's inertia (a 3 g screw spun in its weld): floor it in the "
                    f"part's builder with hoigenbench.sim.objects.thread.floor_part_inertia(parts, body) (threaded_bottle's "
                    f"cap does the same), so the scene and the policy's copy agree")
        self.eq_helix = nm(mujoco.mjtObj.mjOBJ_EQUALITY, f"{self.ent}_{self.name}_helix")
        base_sub = self._subtree(model, self.b_base) - {self.b_fol}
        self.base_geoms = np.array([g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in base_sub], int)
        gname = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ""
        tg = []
        for g in self.base_geoms:
            n = gname(g)
            if any(n == t or n.startswith(t) for t in self.spec.toggle_geoms):
                tg.append((int(g), int(model.geom_contype[g]), int(model.geom_conaffinity[g])))
        self.toggles = tg
        self.toggle_bodies = sorted({int(model.geom_bodyid[g]) for g, _, _ in tg})
        self.dt = float(model.opt.timestep)
        self.EQ = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        jb = model.body_jntadr[self.b_base]
        self.base_free = jb >= 0 and model.jnt_type[jb] == mujoco.mjtJoint.mjJNT_FREE
        self.R_seat = quat_to_mat(np.asarray(self.spec.seat_quat, float))
        self.p_seat = np.asarray(self.spec.seat_pos, float)
        self.q_seat = np.asarray(self.spec.seat_quat, float) / np.linalg.norm(self.spec.seat_quat)

    @staticmethod
    def _subtree(model, root: int) -> set[int]:
        out = {int(root)}
        for b in range(int(root) + 1, model.nbody):
            if int(model.body_parentid[b]) in out:
                out.add(b)
        return out

    def reset(self, model, data) -> None:
        self.engaged = None                       # index of the engaged part, or None
        self.blend = None
        self.acc = [0.0] * len(self.parts)
        self.last_yaw = [None] * len(self.parts)
        self.press_f = [0.0] * len(self.parts)
        self.press_last = [0.0] * len(self.parts)
        self.driven = True
        for e in self.eq:
            data.eq_active[e] = 0
            model.eq_data[e, 3:10] = [0, 0, 0, 1, 0, 0, 0]
        if self.engaged0 is not None:
            i = self.parts.index(self.engaged0)
            data.qpos[self.qh], data.qpos[self.qs] = 0.0, 0.0
            data.qvel[self.vh] = data.qvel[self.vs] = 0.0
            self._set_engaged(model, data, i)
            self.mj.mj_kinematics(model, data)
            # the engaged part starts on the seat: its frame on the follower's (an initial condition, at reset only)
            qa, va = self.part_q[i], self.part_v[i]
            data.qpos[qa:qa + 3] = data.xpos[self.b_fol]
            data.qpos[qa + 3:qa + 7] = data.xquat[self.b_fol]
            data.qvel[va:va + 6] = 0.0
            self.mj.mj_forward(model, data)
        else:
            data.qpos[self.qh], data.qpos[self.qs] = self.phi_eng, self.k * self.phi_eng
            data.qvel[self.vh] = data.qvel[self.vs] = 0.0
            self._set_engaged(model, data, None)
        model.dof_frictionloss[self.vh] = self._friction(float(data.qpos[self.qh]))

    def _set_engaged(self, model, data, i: int | None) -> None:
        for j, e in enumerate(self.eq):
            data.eq_active[e] = 1 if (i is not None and j == i) else 0
        for g, ct, ca in self.toggles:
            model.geom_contype[g] = 0 if i is not None else ct
            model.geom_conaffinity[g] = 0 if i is not None else ca
        for b in self.toggle_bodies:              # MuJoCo also filters per body (the OR of its geoms' bits)
            g0, n = model.body_geomadr[b], model.body_geomnum[b]
            model.body_contype[b] = int(np.bitwise_or.reduce(model.geom_contype[g0:g0 + n])) if n else 0
            model.body_conaffinity[b] = int(np.bitwise_or.reduce(model.geom_conaffinity[g0:g0 + n])) if n else 0
        self.engaged = i

    def _friction(self, phi: float) -> float:
        w = min(max(1.0 - phi / max(self.seat_rad, 1e-9), 0.0), 1.0)
        return self.r["running"] + (self.r["seat_torque"] - self.r["running"]) * w

    def _seat_world(self, data):
        pb, Rb = data.xpos[self.b_base], data.xmat[self.b_base].reshape(3, 3)
        qb = data.xquat[self.b_base]
        return pb + Rb @ self.p_seat, Rb @ self.R_seat, quat_mul(qb, self.q_seat)

    def _rel(self, data, i: int):
        """The part's pose in the seat frame: (position, quaternion)."""
        ps, Rs, qs = self._seat_world(data)
        b = self.b_part[i]
        return Rs.T @ (data.xpos[b] - ps), quat_mul(quat_conj(qs), data.xquat[b])

    # -- per step
    def before_step(self, model, data) -> None:
        phi = float(data.qpos[self.qh])
        model.dof_frictionloss[self.vh] = self._friction(phi)
        if self.engaged is not None:
            if phi >= self.phi_eng - self.RELEASE_EPS:
                self._set_engaged(model, data, None)
                self.blend = None
                self.acc = [0.0] * len(self.parts)
                self.last_yaw = [None] * len(self.parts)
                self.n_release += 1
                data.qpos[self.qh], data.qpos[self.qs] = self.phi_eng, self.k * self.phi_eng
                data.qvel[self.vh] = data.qvel[self.vs] = 0.0
            else:
                if self.blend is not None:
                    self._advance_blend(model)
                if self.spec.coast_stop and not self.driven:
                    data.qvel[self.vh] = data.qvel[self.vs] = 0.0
            return
        c = self.catch
        for i in range(len(self.parts)):
            p_rel, q_rel = self._rel(data, i)
            Rr = quat_to_mat(q_rel)
            tilt = math.acos(max(-1.0, min(1.0, Rr[2, 2])))
            rho = math.hypot(p_rel[0], p_rel[1])
            dh = p_rel[2] - self.h_start
            self.press_f[i] += min(1.0, self.dt / 0.01) * (self.press_last[i] - self.press_f[i])
            if tilt <= self.tilt_max and rho <= c["offset"] and -c["dh_down"] <= dh <= c["dh_up"]:
                yaw = twist_angle_z(q_rel)
                if self.last_yaw[i] is not None:
                    dy = wrap_pi(yaw - self.last_yaw[i]) * self.sgn       # < 0: a turn in the screwing direction
                    if dy < 0.0 and self.press_f[i] < c["press_N"]:
                        dy = 0.0                         # an unpressed turn does not bring the thread starts together
                    self.acc[i] = max(0.0, self.acc[i] - dy)
                self.last_yaw[i] = yaw
                if self.acc[i] >= self.catch_angle:
                    self._engage(model, data, i, p_rel, q_rel)
                    return
            else:
                self.acc[i], self.last_yaw[i] = 0.0, None

    def after_step(self, model, data) -> None:
        if self.engaged is None:
            for i in range(len(self.parts)):
                self.press_last[i] = self._press(model, data, i)
        else:
            self.driven = self._driven(data, self.engaged) if self.spec.coast_stop else True

    def _contacts(self, data, ga: np.ndarray, gb: np.ndarray | None):
        nc = int(data.ncon)
        if nc == 0:
            return np.zeros(0, int)
        g = data.contact.geom[:nc]
        adr = data.contact.efc_address[:nc]
        a = np.isin(g[:, 0], ga) | np.isin(g[:, 1], ga)
        if gb is not None:
            a &= (np.isin(g[:, 0], gb) | np.isin(g[:, 1], gb))
        return np.nonzero(a & (adr >= 0))[0]

    def _press(self, model, data, i: int) -> float:
        """Axial load (N) of part i on the base: its contacts with the base's geoms, normal forces along the axis."""
        idx = self._contacts(data, self.part_geoms[i], self.base_geoms)
        if not len(idx):
            return 0.0
        _, Rs, _ = self._seat_world(data)
        ax = Rs[:, 2]
        f6 = np.zeros(6)
        tot = 0.0
        for k in idx:
            self.mj.mj_contactForce(model, data, int(k), f6)
            n = data.contact.frame[k][:3]
            tot += abs(float(f6[0]) * float(n @ ax))
        return tot

    def _driven(self, data, i: int) -> bool:
        if np.any(data.xfrc_applied[self.b_part[i]]):
            return True
        idx = self._contacts(data, self.part_geoms[i], None)
        if not len(idx):
            return False
        adr = data.contact.efc_address[idx]
        return bool((data.efc_force[adr] > 0.0).any())

    def _engage(self, model, data, i: int, p_rel, q_rel) -> None:
        mj = self.mj
        phi_f = max(0.0, self.phi_eng - self.acc[i])
        s_f = self.k * phi_f
        ps, Rs, qs = self._seat_world(data)
        b = self.b_part[i]
        va = self.part_v[i]
        Rp = data.xmat[b].reshape(3, 3)
        wp = Rp @ data.qvel[va + 3:va + 6]                 # free joint: angular velocity in the body frame
        wb = np.zeros(6)
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, self.b_base, wb, 0)
        w_axis = float((wp - wb[:3]) @ Rs[:, 2]) * self.sgn      # about the axis, screwing-in negative
        omega = min(w_axis, 0.0)                                  # dphi/dt (only screwing in at the catch)
        data.qpos[self.qh], data.qpos[self.qs] = phi_f, s_f
        data.qvel[self.vh], data.qvel[self.vs] = omega, self.k * omega
        pf = np.array([0.0, 0.0, s_f])
        qf = quat_z(self.sgn * phi_f)
        Rf = quat_to_mat(qf)
        rel_p = Rf.T @ (p_rel - pf)
        rel_q = quat_mul(quat_conj(qf), q_rel)
        rel_q = rel_q / np.linalg.norm(rel_q)
        target_q = quat_z(twist_angle_z(rel_q))
        e = self.eq[i]
        self.blend = {"i": i, "p0": rel_p, "q0": rel_q, "q1": target_q, "t": 0.0}
        model.eq_data[e, 3:6] = rel_p
        model.eq_data[e, 6:10] = rel_q
        self._set_engaged(model, data, i)
        self.acc = [0.0] * len(self.parts)
        self.last_yaw = [None] * len(self.parts)
        self.press_f = [0.0] * len(self.parts)
        self.n_engage += 1

    def _advance_blend(self, model) -> None:
        b = self.blend
        b["t"] += self.dt
        s = min(1.0, b["t"] / self.BLEND_S)
        s = s * s * (3 - 2 * s)
        q0, q1 = b["q0"], b["q1"]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q = (1 - s) * q0 + s * q1
        e = self.eq[b["i"]]
        model.eq_data[e, 3:6] = (1 - s) * b["p0"]
        model.eq_data[e, 6:10] = q / np.linalg.norm(q)
        if s >= 1.0:
            self.blend = None

    # -- logging
    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_thread_engaged": float(self.engaged is not None),
                f"{self.name}_thread_angle": float(data.qpos[self.qh]),
                f"{self.name}_thread_h": float(data.qpos[self.qs]),
                f"{self.name}_thread_part": float(-1 if self.engaged is None else self.engaged)}

    def thread_load(self, model, data) -> float:
        """While engaged: the weld's translational force plus the helix force (the thread's load)."""
        if self.engaged is None or data.nefc == 0:
            return 0.0
        n = data.nefc
        eq = data.efc_type[:n] == self.EQ
        w = np.nonzero(eq & (data.efc_id[:n] == self.eq[self.engaged]))[0]
        hx = np.nonzero(eq & (data.efc_id[:n] == self.eq_helix))[0]
        fw = float(np.linalg.norm(data.efc_force[w[:3]])) if len(w) >= 3 else 0.0
        return fw + (float(np.abs(data.efc_force[hx]).sum()) if len(hx) else 0.0)

    def constraint_contacts(self, model, data):
        if self.engaged is None:
            return []
        ps, Rs, _ = self._seat_world(data)
        F = max(1.0, self.thread_load(model, data))
        return [(self.ent, self.parts[self.engaged], F, ps.copy(), Rs[:, 2].copy())]

    # -- snapshots
    def get_state(self, model, data) -> dict[str, Any]:
        b = self.blend
        return {"engaged": self.engaged,
                "blend": None if b is None else {"i": int(b["i"]), "p0": np.asarray(b["p0"], float).tolist(),
                                                 "q0": np.asarray(b["q0"], float).tolist(),
                                                 "q1": np.asarray(b["q1"], float).tolist(), "t": float(b["t"])},
                "acc": [float(x) for x in self.acc], "last_yaw": [None if y is None else float(y) for y in self.last_yaw],
                "press_f": [float(x) for x in self.press_f], "press_last": [float(x) for x in self.press_last],
                "driven": bool(self.driven), "n_engage": int(self.n_engage), "n_release": int(self.n_release),
                "eq_data": [model.eq_data[e].tolist() for e in self.eq],
                "frictionloss": float(model.dof_frictionloss[self.vh])}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self._set_engaged(model, data, state["engaged"])
        b = state.get("blend")
        self.blend = None if b is None else {"i": int(b["i"]), "p0": np.array(b["p0"]), "q0": np.array(b["q0"]),
                                             "q1": np.array(b["q1"]), "t": float(b["t"])}
        self.acc = [float(x) for x in state["acc"]]
        self.last_yaw = [None if y is None else float(y) for y in state["last_yaw"]]
        self.press_f = [float(x) for x in state["press_f"]]
        self.press_last = [float(x) for x in state["press_last"]]
        self.driven = bool(state["driven"])
        self.n_engage, self.n_release = int(state["n_engage"]), int(state["n_release"])
        for e, row in zip(self.eq, state["eq_data"]):
            model.eq_data[e] = row
        model.dof_frictionloss[self.vh] = float(state["frictionloss"])

    # -- convenience for rigs / tests
    def state(self, model, data) -> dict[str, Any]:
        out = {"engaged": None if self.engaged is None else self.parts[self.engaged],
               "phi": float(data.qpos[self.qh]), "h": float(data.qpos[self.qs]),
               "turns_from_seat": float(data.qpos[self.qh]) / (2 * math.pi)}
        for i, p in enumerate(self.parts):
            p_rel, q_rel = self._rel(data, i)
            out[p] = {"h": float(p_rel[2]), "offset": float(math.hypot(p_rel[0], p_rel[1])),
                      "tilt_deg": math.degrees(math.acos(max(-1, min(1, quat_to_mat(q_rel)[2, 2])))),
                      "yaw": twist_angle_z(q_rel), "press_N": float(self.press_f[i])}
        return out
