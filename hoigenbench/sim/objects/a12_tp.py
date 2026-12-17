"""Toilet-paper holder with a spring-loaded spindle, the old core tube on it, and a toilet-paper roll
(ADL-006 replace_tp_roll). New file; scene.py discovers it. Unique type names `a12_tp_holder`, `a12_tp_roll`.
No existing builder changes.

    - name: holder
      type: a12_tp_holder
      pos: [0.45, -0.10, 0.80]     # on the wall FACE, at the spindle axis' height, midway between the arms
      params: {face: "-x"}          # the wall faces -x (a2_wall's wall_panel at x = 0.45)
    - name: roll
      type: a12_tp_roll
      on_table: [-0.15, 0.20]
      params: {}

a12_tp_holder. Frame: origin on the wall face; local x out of the wall (into the room), local y along the wall (the
spindle axis; face "-x" maps local x -> world -x, local y -> world -y), z up. Parts:
  * static (`<name>`): a back plate on the wall and two arms 132 mm apart (inner faces); each arm has a SOCKET (a square
    hole 12 x 12 mm, 5 mm deep) facing the other arm on the spindle axis, 70 mm out from the wall;
  * SPINDLE (`<name>_spindle`, free body, logged): a 20 mm tube 100 mm long with a FIXED TIP (capsule r 4.5 mm) at its
    -y end (16 mm exposed) that sits 5 mm deep in the -y socket, and a PLUNGER (child body on a slide joint along the axis, logged as
    part of the spindle entity) at its +y end pushed outward by the joint's own MJCF spring (preload 3 N installed, 7.2 N
    at full 16 mm compression) into the +y socket. Pushing the spindle 5 mm toward +y compresses the plunger and frees
    the fixed tip; the spindle then swings out and the plunger slides out of its socket. Reinserting = the reverse
    (the plunger's spring snaps the fixed tip into its socket);
  * OLD TUBE (`<name>_tube`, free body, logged): an empty cardboard core on the spindle (rigid 12-sided thin tube).
a12_tp_roll: a toilet-paper roll as a rigid 12-sided annulus (a free body; standing on its end by default). Its local
z is the roll's axis; the paper unwinds as the roll turns about local +z (right-hand rule): mounted with local +z
along the holder's `over_axis_world`, the paper feeds over the top and hangs on the room side ("over the front").
The +z end face carries a blue ring (the marked end).
Nothing is scripted; the spring is the plunger joint's own; obs extras (QHook, read only): `<name>_plunger_q` (m, 0 =
fully extended, negative = compressed).

Numbers (labels: [V] read on the source, [V-cit] seen in a secondary source / search summary, [D] derived,
[E] estimate, [C] chosen):
  holder: ADA 2010 604.7: the dispenser's outlet 15-48 in (0.38-1.22 m) above the floor, 7-9 in in front of the water
    closet [V-cit]; arm inner span 132 mm, sockets 5 mm deep (12 mm square, a 9 mm tip: tilts ~25 deg in it), axis 70 mm out from the wall [E: standard recessed / post
    holders take a 4-4.5 in roll on a ~5.5 in spindle]
  spindle: 20 mm OD, 100 mm tube + 21 / 23 mm tips (144 mm extended), 16 mm plunger travel [E: spring-loaded spindles ~5.25-6 in extended, 3/4-7/8
    in OD]; spring 300 N/m, 3 N installed, 7.2 N fully compressed [E: a light hand squeeze]; spindle 25 g, plunger 8 g [E]
  roll: 100 mm wide, 115 mm OD, 42 mm core ID, 0.12 kg [E: standard rolls are 3.9-4.5 in wide, ~4.5 in across, on
    1.6-1.7 in cores [V-cit], 100-150 g]; core tube 45 mm OD (1.5 mm wall: a rigid stand-in for ~0.6 mm board), 6 g [E]
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

FIX_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
PROP_CONTACT = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
                'contype="16" conaffinity="17" group="0"')
# the spindle's parts: as PROP_CONTACT but solref 0.01 (a 33 g spindle with a 4 ms contact time constant at dt 2 ms
# chattered +-2 mm in its sockets under a hand's push: rig, 2026-11-15; MuJoCo asks timeconst >= 2 dt) [C]
SPINDLE_CONTACT = PROP_CONTACT.replace('solref="0.004 1"', 'solref="0.01 1"')
CHROME_RGBA = "0.80 0.81 0.83 1"
PLASTIC_RGBA = "0.92 0.92 0.90 1"
PAPER_RGBA = "0.98 0.98 0.96 1"
CORE_RGBA = "0.70 0.55 0.38 1"
MARK_RGBA = "0.20 0.40 0.85 1"

HOLDER_DEFAULTS: dict[str, Any] = {
    "face": "-x", "span": 0.132, "arm_t": 0.014, "arm_h": 0.040, "arm_out": 0.085, "axis_out": 0.070,
    "sock_half": 0.006, "sock_depth": 0.005, "plate": [0.006, 0.20, 0.06],
    "tube_len": 0.100, "tube_r": 0.010, "tip_r": 0.0045, "fixed_tip_len": 0.021, "plunger_tip_len": 0.023,
    "travel": 0.016, "spring_k": 300.0, "installed_compression": 0.002, "preload_N": 3.0,
    "spindle_mass": 0.025, "plunger_mass": 0.008, "plunger_damping": 0.3, "plunger_armature": 0.01,
    "core": {"od": 0.045, "id": 0.042, "length": 0.100, "mass": 0.006, "n_seg": 12},
}
ROLL_DEFAULTS: dict[str, Any] = {"od": 0.115, "id": 0.042, "length": 0.100, "mass": 0.12, "n_seg": 12,
                                 "core_rgba": None, "upright": True}


class QHook(Hook):
    """Reports joint positions (obs extras). Applies no force."""

    def __init__(self, keys: dict[str, str]):
        self.keys = keys
        self.adr: dict[str, int] = {}

    def bind(self, model, data) -> None:
        import mujoco
        for k, j in self.keys.items():
            self.adr[k] = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])

    def extra(self, model, data) -> dict[str, Any]:
        return {k: float(data.qpos[a]) for k, a in self.adr.items()}


def _box(name, lo, hi, rgba, contact, mass=None) -> str:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return (f'<geom name="{name}" type="box" pos="{fv((lo + hi) / 2)}" size="{fv((hi - lo) / 2)}" rgba="{rgba}" '
            f'{contact}{m}/>')


def _quat_from_R(R) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def _rotz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def annulus_geoms(name: str, od: float, idm: float, length: float, mass: float, n: int, rgba: str,
                  mark: bool = False) -> str:
    """A rigid n-sided annulus about local z (z from -length/2 to +length/2): n boxes whose inner faces form a regular
    n-gon of inradius id/2 (one face on top, +y local up when the axis is horizontal) and whose outer faces reach od/2."""
    ri, ro = idm / 2, od / 2
    half_t = ro * math.tan(math.pi / n) * 1.02
    out = []
    for k in range(n):
        a = math.pi / 2 + 2 * math.pi * k / n
        c = (ri + ro) / 2
        quat = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
        out.append(f'<geom name="{name}_seg{k:02d}" type="box" pos="{fv((c * math.cos(a), c * math.sin(a), 0.0))}" '
                   f'quat="{fv(quat)}" size="{fv(((ro - ri) / 2, half_t, length / 2))}" rgba="{rgba}" '
                   f'{PROP_CONTACT} mass="{f(mass / n)}"/>')
    if mark:   # a thin blue ring on the +z end face (visual + contact like the rest; 0.5 mm proud)
        out.append(f'<geom name="{name}_mark" type="cylinder" pos="0 0 {f(length / 2 + 0.00025)}" '
                   f'size="{f((ri + ro) / 2)} 0.00025" rgba="{MARK_RGBA}" contype="0" conaffinity="0" group="1" '
                   f'mass="0.0001"/>')
    return "".join(out)


@register("a12_tp_holder")
def build_a12_tp_holder(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**HOLDER_DEFAULTS, **(params or {})}
    d["core"] = {**HOLDER_DEFAULTS["core"], **(params or {}).get("core", {})}
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    face = d["face"]
    if face == "-x":
        R0 = np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])
    elif face == "+x":
        R0 = np.eye(3)
    else:
        raise ValueError(f"a12_tp_holder face {face!r}: '-x' or '+x'")
    if ctx is not None and ctx.quat is not None:
        R0 = _rotz(np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat)) @ R0
    W = lambda v: p0 + R0 @ np.asarray(v, float)          # noqa: E731
    hs, at, ah, ao, ax = d["span"] / 2, d["arm_t"], d["arm_h"] / 2, d["arm_out"], d["axis_out"]
    sh, sd = d["sock_half"], d["sock_depth"]
    pw, pl, ph = d["plate"]
    geoms = [_box(f"{name}_plate", (0, -pl / 2, -ph / 2), (pw, pl / 2, ph / 2), CHROME_RGBA, FIX_CONTACT)]
    for s, sg in (("n", -1.0), ("p", 1.0)):     # arm on the -y side ("n") and on the +y side ("p")
        y_in, y_bot, y_out = sg * hs, sg * (hs + sd), sg * (hs + at)
        ylo = lambda a, b: (min(a, b), max(a, b))            # noqa: E731
        yb = ylo(y_bot, y_out)
        ys = ylo(y_in, y_bot)
        geoms += [
            _box(f"{name}_arm_{s}_back", (pw, yb[0], -ah), (ao, yb[1], ah), CHROME_RGBA, FIX_CONTACT),
            _box(f"{name}_arm_{s}_wall", (pw, ys[0], -ah), (ax - sh, ys[1], ah), CHROME_RGBA, FIX_CONTACT),
            _box(f"{name}_arm_{s}_room", (ax + sh, ys[0], -ah), (ao, ys[1], ah), CHROME_RGBA, FIX_CONTACT),
            _box(f"{name}_arm_{s}_top", (ax - sh, ys[0], sh), (ax + sh, ys[1], ah), CHROME_RGBA, FIX_CONTACT),
            _box(f"{name}_arm_{s}_bot", (ax - sh, ys[0], -ah), (ax + sh, ys[1], -sh), CHROME_RGBA, FIX_CONTACT),
        ]
    q_static = _quat_from_R(R0)
    xml = f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q_static)}">' + "".join(geoms) + "</body>"
    # spindle (free): body frame at the spindle centre on the axis; local z of the BODY = the holder's +y (axis)
    tl, tr, rt = d["tube_len"], d["tube_r"], d["tip_r"]
    ftl, ptl, trav = d["fixed_tip_len"], d["plunger_tip_len"], d["travel"]
    # the fixed tip ends at the -y socket's bottom (-(hs + sd)) when the spindle sits against it
    yc = -(hs + sd) + ftl + tl / 2                       # spindle centre (holder y) at its installed seat
    Rs = R0 @ np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])   # body x = holder x, body z = holder +y, body y = -z
    qs = _quat_from_R(Rs)
    ps = W((ax, yc, 0.0))
    k = d["spring_k"]
    pre, ic = d["preload_N"], d["installed_compression"]
    # plunger q = 0 fully extended: its tip end at body z = tl/2 + ptl, tip to tip ftl + tl + ptl = the socket bottoms'
    # span + ic, so installed it is compressed by ic; spring force k (springref - q) = preload at q = -ic
    sref = -ic + pre / k
    ms, mp = d["spindle_mass"], d["plunger_mass"]
    spindle_xml = (f'<body name="{name}_spindle" pos="{fv(ps)}" quat="{fv(qs)}"><freejoint name="{name}_spindle_free"/>'
                   f'<geom name="{name}_spindle_tube" type="capsule" fromto="0 0 {f(-tl / 2 + tr)} 0 0 {f(tl / 2 - tr)}" '
                   f'size="{f(tr)}" rgba="{PLASTIC_RGBA}" {SPINDLE_CONTACT} mass="{f(ms * 0.8)}"/>'
                   f'<geom name="{name}_spindle_fixtip" type="capsule" fromto="0 0 {f(-tl / 2 - ftl + rt)} 0 0 {f(-tl / 2 + rt)}" '
                   f'size="{f(rt)}" rgba="{PLASTIC_RGBA}" {SPINDLE_CONTACT} mass="{f(ms * 0.2)}"/>'
                   f'<body name="{name}_plunger" pos="0 0 {f(tl / 2)}">'
                   f'<joint name="{name}_plunger_slide" type="slide" axis="0 0 1" range="{f(-trav)} 0" limited="true" '
                   f'stiffness="{f(k)}" springref="{f(sref)}" damping="{f(d["plunger_damping"])}" '
                   f'armature="{d["plunger_armature"]:.3g}"/>'
                   f'<geom name="{name}_plunger_tip" type="capsule" fromto="0 0 {f(-0.004)} 0 0 {f(ptl - rt)}" '
                   f'size="{f(rt)}" rgba="{PLASTIC_RGBA}" {SPINDLE_CONTACT} mass="{f(mp)}"/>'
                   f'</body></body>')
    # old core tube (free) resting on the spindle: its axis along the holder's y, the top inner face on the tube's top
    c = d["core"]
    ri_c = c["id"] / 2
    # body local y must point up for the annulus' top face: body z = holder +y, body y = up -> body x = y x z
    Rt = R0 @ np.column_stack([np.cross([0, 0, 1.0], [0, 1.0, 0]), [0, 0, 1.0], [0, 1.0, 0]])
    qt = _quat_from_R(Rt)
    pt = W((ax, yc, tr - ri_c + 0.0002))
    tube_xml = (f'<body name="{name}_tube" pos="{fv(pt)}" quat="{fv(qt)}"><freejoint name="{name}_tube_free"/>'
                + annulus_geoms(f"{name}_tube", c["od"], c["id"], c["length"], c["mass"], c["n_seg"], CORE_RGBA)
                + "</body>")
    worldbody = xml + spindle_xml + tube_xml
    # paper over the front: unwinding about axis a (right-hand) moves the roll's top at v = a x z_up; it must move
    # toward the room (x_room), so a = z_up x x_room (then (z x x) x z = x)
    x_room = R0 @ np.array([1.0, 0, 0])
    over = np.cross([0.0, 0.0, 1.0], x_room)
    const = {
        "kind": "a12_tp_holder", "entity": name, "mass": 0.0,
        "face": face, "x_room_world": [float(v) for v in x_room], "axis_world": [float(v) for v in R0 @ [0, 1.0, 0]],
        "over_axis_world": [float(v) for v in over],
        "sockets_world": {"n": [float(v) for v in W((ax, -(hs + sd), 0.0))], "p": [float(v) for v in W((ax, hs + sd, 0.0))]},
        "socket_mouths_world": {"n": [float(v) for v in W((ax, -hs, 0.0))], "p": [float(v) for v in W((ax, hs, 0.0))]},
        "sock_half": sh, "sock_depth": sd, "span": d["span"],
        "spindle": {"entity": f"{name}_spindle", "center0_world": [float(v) for v in ps], "tube_len": tl, "tube_r": tr,
                    "tip_r": rt, "fixed_tip_local": [0.0, 0.0, -tl / 2 - ftl], "plunger_tip_local_q0": [0.0, 0.0, tl / 2 + ptl],
                    "travel": trav, "spring_k": k, "springref": sref, "installed_q": -ic},
        "core": {"entity": f"{name}_tube", **c, "center0_world": [float(v) for v in pt]},
        "params": {kk: vv for kk, vv in d.items() if kk != "core"},
        "refs": ["ADA 2010 604.7 dispenser 15-48 in high, 7-9 in in front of the WC [V-cit]",
                 "roll 3.9-4.5 in wide on 1.6-1.7 in cores [V-cit]", "holder / spindle / spring: estimates (a12_tp.py)"],
    }
    small = {"kind": "fixture_part", "mass": 0.0}
    hook = QHook({f"{name}_plunger_q": f"{name}_plunger_slide"})
    return ObjectParts(name=name, worldbody=worldbody,
                       entities={name: [name], f"{name}_spindle": [f"{name}_spindle", f"{name}_plunger"],
                                 f"{name}_tube": [f"{name}_tube"]},
                       object_frames={f"{name}_spindle": f"{name}_spindle", f"{name}_tube": f"{name}_tube"},
                       constants={name: const,
                                  f"{name}_spindle": {"kind": "a12_tp_spindle", "mass": ms + mp,
                                                      "aabb": [[-tr, -tr, -tl / 2 - ftl], [tr, tr, tl / 2 + ptl]]},
                                  f"{name}_tube": {"kind": "a12_tp_core", "mass": c["mass"], "od": c["od"],
                                                   "id": c["id"], "length": c["length"],
                                                   "aabb": [[-c["od"] / 2, -c["od"] / 2, -c["length"] / 2],
                                                            [c["od"] / 2, c["od"] / 2, c["length"] / 2]]}},
                       hooks=[hook], init_qpos={f"{name}_plunger_slide": [-ic]})


@register("a12_tp_roll")
def build_a12_tp_roll(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**ROLL_DEFAULTS, **(params or {})}
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    pos = p0.copy()
    if d["upright"] and ctx is not None and ctx.table_top_z is not None:
        pos[2] = ctx.table_top_z + d["length"] / 2 + 0.0005
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(q0)}"><freejoint name="{name}_free"/>'
           + annulus_geoms(name, d["od"], d["id"], d["length"], d["mass"], d["n_seg"], PAPER_RGBA, mark=True)
           + "</body>")
    const = {"kind": "a12_tp_roll", "entity": name, "mass": d["mass"], "od": d["od"], "id": d["id"],
             "length": d["length"], "unwind_axis_local": [0.0, 0.0, 1.0],
             "aabb": [[-d["od"] / 2, -d["od"] / 2, -d["length"] / 2], [d["od"] / 2, d["od"] / 2, d["length"] / 2]], "marked_end_local": [0.0, 0.0, d["length"] / 2],
             "params": dict(d), "refs": ["roll 3.9-4.5 in wide on 1.6-1.7 in cores [V-cit]; 100-150 g [E]"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})


# ---- v6 (2026-12-06; opt-in new type, a12_tp_holder unchanged): an UPRIGHT single-post holder.
# A wall plate, a short arm out from the wall, a flange the roll rests on and a vertical post the core slides down over
# (e.g. KOHLER K-78383 "Vertical Toilet Paper Holder", KOHLER Margaux K-16255 "Vertical Wall-Mount Single Post", Gatco
# Latitude II "Upright" (8 in high, 4 1/4 in from the wall) [V-cit]). No spring spindle: the old tube lifts off the post and
# the new roll drops on; gravity keeps it on. The post is shorter than the roll (60 of 100 mm) so the fingers that hold a
# roll by its top can let go once it sits on the flange [E].
POST_DEFAULTS: dict[str, Any] = {
    "face": "-x", "plate": [0.006, 0.050, 0.060], "axis_out": 0.072, "arm_w": 0.016, "arm_h": 0.012,
    "flange_r": 0.030, "flange_t": 0.004, "post_r": 0.011, "post_len": 0.060,
    "core": {"od": 0.045, "id": 0.042, "length": 0.100, "mass": 0.006, "n_seg": 12},
}


@register("a12_tp_post")
def build_a12_tp_post(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**POST_DEFAULTS, **(params or {})}
    d["core"] = {**POST_DEFAULTS["core"], **(params or {}).get("core", {})}
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)   # the flange's top on the post axis
    if d["face"] == "-x":
        R0 = np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])
    elif d["face"] == "+x":
        R0 = np.eye(3)
    else:
        raise ValueError(f"a12_tp_post face {d['face']!r}: '-x' or '+x'")
    W = lambda v: p0 + R0 @ np.asarray(v, float)          # noqa: E731
    pw, pl, ph = d["plate"]
    ax, aw, ah = d["axis_out"], d["arm_w"] / 2, d["arm_h"]
    fr, ft, pr, plen = d["flange_r"], d["flange_t"], d["post_r"], d["post_len"]
    # local frame: origin = the post axis at the flange top, x = out of the wall; the plate's back is at x = -ax
    geoms = [_box(f"{name}_plate", (-ax, -pl / 2, -ph / 2), (-ax + pw, pl / 2, ph / 2), CHROME_RGBA, FIX_CONTACT),
             _box(f"{name}_arm", (-ax + pw, -aw, -ft - ah), (0.0, aw, -ft), CHROME_RGBA, FIX_CONTACT),
             f'<geom name="{name}_flange" type="cylinder" pos="0 0 {f(-ft / 2)}" size="{f(fr)} {f(ft / 2)}" '
             f'rgba="{CHROME_RGBA}" {FIX_CONTACT}/>',
             f'<geom name="{name}_post" type="capsule" fromto="0 0 0 0 0 {f(plen - pr)}" size="{f(pr)}" '
             f'rgba="{CHROME_RGBA}" {FIX_CONTACT}/>']
    pc = W((-ax, 0.0, 0.0))     # body origin = the wall-side plate centre
    pa = p0 - pc
    geoms_xml = "".join(geoms)
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(_quat_from_R(R0))}">' + geoms_xml + "</body>")
    c = d["core"]
    pt = p0 + np.array([0.0, 0.0, c["length"] / 2 + 0.0005])
    tube_xml = (f'<body name="{name}_tube" pos="{fv(pt)}"><freejoint name="{name}_tube_free"/>'
                + annulus_geoms(f"{name}_tube", c["od"], c["id"], c["length"], c["mass"], c["n_seg"], CORE_RGBA)
                + "</body>")
    const = {"kind": "a12_tp_post", "entity": name, "mass": 0.0, "face": d["face"],
             "axis_world": [0.0, 0.0, 1.0], "post_base_world": [float(v) for v in p0],
             "post_top_world": [float(v) for v in p0 + np.array([0.0, 0.0, plen])], "post_r": pr, "post_len": plen,
             "flange_r": fr, "wall_x": float(pc[0]), "plate_offset": [float(v) for v in pa],
             "core": {"entity": f"{name}_tube", **c, "center0_world": [float(v) for v in pt]},
             "params": {kk: vv for kk, vv in d.items() if kk != "core"},
             "refs": ["KOHLER K-78383 vertical toilet paper holder; KOHLER Margaux K-16255 vertical single post; Gatco "
                      "Latitude II upright 8 in high, 4 1/4 in deep [V-cit]", "roll 3.9-4.5 in wide on 1.6-1.7 in cores [V-cit]"]}
    return ObjectParts(name=name, worldbody=xml + tube_xml,
                       entities={name: [name], f"{name}_tube": [f"{name}_tube"]},
                       object_frames={f"{name}_tube": f"{name}_tube"},
                       constants={name: const,
                                  f"{name}_tube": {"kind": "a12_tp_core", "mass": c["mass"], "od": c["od"], "id": c["id"],
                                                   "length": c["length"],
                                                   "aabb": [[-c["od"] / 2, -c["od"] / 2, -c["length"] / 2],
                                                            [c["od"] / 2, c["od"] / 2, c["length"] / 2]]}})
