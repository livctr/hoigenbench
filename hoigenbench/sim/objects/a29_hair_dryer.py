"""ADL-039 "Put away a hair dryer": `a29_hair_dryer_set` builds three
logged objects and one cord:

* `<name>` the hair dryer: a free body, catalog `hair_dryer` geometry (barrel capsule r 40 mm x 160 mm, grip capsule
  r 16 mm x 100 mm; catalog frame: lying on its side, origin under the barrel, x along the barrel (+x = nozzle), the grip
  along +y), 0.55 kg (catalog, conair_256 [U]) split barrel 0.42 / grip 0.13 [E]. The grip axis is lowered from the
  catalog's z 0.020 to 0.016 so that barrel and grip both rest on the table [E].
* `<name>_cord` the power cord: a 1D flexcomp (inextensible-edge limp string: the
  only cord model that runs under the body's implicitfast + CG + noslip solver on 4.0.1) INSIDE the dryer body, vertex 0
  pinned at the grip's butt (where a real cord leaves the handle). 0.55 m, 10 mm segments (a wrap on the 32 mm grip
  needs <= ~1 mm chord sag: wrap rig), radius 3.5 mm, 30 g (16-18 AWG SPT-2 /
  HPN dryer cord ~50-60 g/m [E]), friction 0.6 (PVC jacket on ABS [E]). Contact with the dryer's own grip works
  (wrap rig: a helix on the grip stays draped, r_min 18.7 vs 19.5 mm). Self-collision off (cost; a 1D flex
  wrap does not need it while turns lie side by side) [chosen]. MODEL LIMIT: light vertices let the cord stretch under
  tension (34 mm at 5 N, 197 mm at 15 N: cord probe): the task pulls the plug
  by its body (2026-11-15).
* `plug` (logged name from params `plug_name`) a NEMA 1-15 plug: a free body (body 34 x 18 x 26 mm, two blades 6.35 x
  1.5 x 15.9 mm 12.7 mm apart, NEMA WD-6 [U]; 30 g [E]) joined to the cord's last vertex by an OBJECT-INTERNAL equality
  connect `<name>_cordplug` (the cord is molded into the plug: one product). Nothing ties
  the plug or cord to the outlet, the table or the body.
* `outlet` (params `outlet_name`) a static receptacle box on the table (the wall outlet's stand-in, within seated
  reach): face plate with two slots; behind each slot a fixed wall and a spring-loaded contact leaf (MJCF slide joint
  with a spring, k 4000 N/m, preload 28 N [chosen]) that presses the blade against the wall. Leaf armature 0.05 kg
  and damping 20 N s/m [chosen, numerical]: a 2 g leaf on 4000 N/m has a 4 ms period (2 time steps) and, under the
  scene's solver (CG 100 iterations, not converged with the body), flew off the blade at the first step; at 0.05 kg
  the period is 22 ms. Only the leaf's transient changes; the static preload (and so the withdrawal force) does not. The plug is held by
  CONTACT FRICTION alone (blade-leaf / blade-wall mu 0.3, brass on brass [E]); withdrawal 15.2-15.6 N at 28 N preload
  (A26 plug_rig.json; UL 498 asks >= ~13 N of a test plug [U]); no hook, no weld, no breakaway law.

Frames: the dryer's pose = ctx (pos z = table top; yaw from the scene item); `outlet_pos` [x, y] world, `outlet_yaw_deg`
(0 = the face toward -y, i.e. toward the seated person), `outlet_height` = the slot centre above the table. The cord is
laid on the table from the grip's butt to the plug as one smooth curve whose arc length is the cord's (a sideways bulge
solved by bisection), so any dryer pose within the perturbation ranges gets a resting cord.

Logging: extra/<name>_cord_verts (V x 3 world, every frame; a4_flex.VertsHook). Constants: dryer {grip axis (local),
butt, parts}, plug {seated pose, blade geometry, exit distance}, outlet {face centre, normal, slot depth}, cord
{nodes, length, segment}.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .a4_flex import VertsHook
from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, quat_mul, quat_to_mat

PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
OBJ_BITS = 'contype="16" conaffinity="17"'
MU_BLADE = 0.3                                                   # estimate (brass on brass, dry)
BLADE_CON = f'condim="4" friction="{MU_BLADE} 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"'
STATIC_CON = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1"'
CORD_EDGE = 'equality="true" solref="0.004 1" solimp="0.99 0.999 0.001"'
CORD_CON = ('condim="3" solref="0.004 1" solimp="0.99 0.999 0.001" priority="1" contype="16" conaffinity="1"')

DEFAULTS = {
    "barrel_r": 0.04, "barrel_half": 0.08, "grip_r": 0.016, "grip_half": 0.05, "grip_x": -0.04, "grip_y": 0.10,
    "grip_z": 0.016, "m_barrel": 0.42, "m_grip": 0.13,
    "cord_length": 0.55, "cord_seg": 0.01, "cord_r": 0.0035, "cord_mass": 0.03, "cord_friction": 0.6,
    "outlet_pos": [0.34, 0.36], "outlet_yaw_deg": 0.0, "outlet_height": 0.10,
    "leaf_k": 4000.0, "leaf_preload": 28.0, "leaf_armature": 0.05, "leaf_damping": 20.0,
    "plug_name": "plug", "outlet_name": "outlet",
    # 2026-12-04, opt-in (None = unchanged): plug body half extents [x, y (behind the face, toward the room), z] m
    # and body mass kg. hair_dryer v2 uses an immersion-protection (ALCI) plug body: UL 859 has required one on hand-held
    # hair dryers since 1991; those plugs are boxes that stand ~40-60 mm out from the receptacle face [E].
    "plug_half": None, "plug_mass": None,
}
# NEMA 1-15 (A26 plug_rig.py): blade length, width, thickness, spacing
BL, BW, BT, SP = 0.0159, 0.00635, 0.0015, 0.0127
PLUG_HALF = (0.017, 0.009, 0.013)                              # estimate: plug body 34 x 18 x 26 mm
Y_PLUG = -0.006 - 0.0005 - PLUG_HALF[1]                         # plug body centre (outlet frame) when seated
EXIT_D = (Y_PLUG + PLUG_HALF[1] + BL) + 0.006                   # withdrawal at which the blade tips clear the face


def _yawq(deg: float) -> np.ndarray:
    a = np.radians(deg) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


def _box(name, c, h, con, extra=""):
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" {con} {extra}/>'


def outlet_xml(name: str, p: dict) -> str:
    """Receptacle geoms in the outlet frame (A26 plug_rig.py): y = into the wall, the face plate y in [-0.006, 0], the
    slots y in [0, 0.020]; plus a housing around the slots and a stand down to the table (static)."""
    g = []
    face = [((0, -0.003, 0.0215), (0.035, 0.003, 0.0165)), ((0, -0.003, -0.0215), (0.035, 0.003, 0.0165)),
            ((0, -0.003, 0), (SP / 2 - 0.002, 0.003, 0.005)),
            ((SP / 2 + 0.002 + 0.0125, -0.003, 0), (0.0125, 0.003, 0.005)),
            ((-SP / 2 - 0.002 - 0.0125, -0.003, 0), (0.0125, 0.003, 0.005))]
    for i, (c, h) in enumerate(face):
        g.append(_box(f"{name}_face{i}", c, h, BLADE_CON, 'rgba="0.95 0.94 0.9 1"'))
    leaves = []
    k = float(p["leaf_k"])
    off = float(p["leaf_preload"]) / k
    for i, sx in enumerate((-SP / 2, SP / 2)):
        s = 1 if sx > 0 else -1
        wall_x = sx + (BT / 2 + 0.001) * s
        g.append(_box(f"{name}_wall{i}", (wall_x, 0.010, 0), (0.001, 0.010, 0.006), BLADE_CON, 'rgba="0.7 0.6 0.3 1"'))
        g.append(_box(f"{name}_top{i}", (sx, 0.010, BW / 2 + 0.0015), (0.003, 0.010, 0.001), BLADE_CON))
        g.append(_box(f"{name}_bot{i}", (sx, 0.010, -BW / 2 - 0.0015), (0.003, 0.010, 0.001), BLADE_CON))
        lx = sx - (BT / 2 + 0.001) * s
        leaves.append(f'<body name="{name}_leaf{i}" pos="{fv((lx, 0.010, 0))}"><joint name="{name}_leafj{i}" type="slide" '
                      f'axis="{s} 0 0" range="-0.002 0.002" stiffness="{f(k)}" springref="{off:.6f}" damping="{f(p["leaf_damping"])}" '
                      f'armature="{f(p["leaf_armature"])}"/><geom name="{name}_leafg{i}" type="box" size="0.001 0.008 0.0025" mass="0.002" '
                      f'{BLADE_CON} rgba="0.7 0.6 0.3 1"/></body>')
    # housing (static, clear of the leaves' travel and the blades): back, top, bottom and side covers
    hc = 'rgba="0.95 0.94 0.9 1"'
    g.append(_box(f"{name}_back", (0, 0.0355, 0), (0.035, 0.0145, 0.038), STATIC_CON, hc))
    g.append(_box(f"{name}_ctop", (0, 0.0105, 0.02275), (0.035, 0.0105, 0.01525), STATIC_CON, hc))
    g.append(_box(f"{name}_cbot", (0, 0.0105, -0.02275), (0.035, 0.0105, 0.01525), STATIC_CON, hc))
    g.append(_box(f"{name}_cl", (-0.02275, 0.0105, 0), (0.01225, 0.0105, 0.0075), STATIC_CON, hc))
    g.append(_box(f"{name}_cr", (0.02275, 0.0105, 0), (0.01225, 0.0105, 0.0075), STATIC_CON, hc))
    hz = float(p["outlet_height"]) - 0.038                     # stand: table top to the housing's bottom
    g.append(_box(f"{name}_stand", (0, 0.022, -0.038 - hz / 2), (0.035, 0.028, hz / 2), STATIC_CON, hc))
    return "".join(g) + "".join(leaves)


def cord_path(A: np.ndarray, u: np.ndarray, Pend: np.ndarray, n_out: np.ndarray, z_lay: float, L: float,
              side: float = 1.0) -> np.ndarray:
    """Dense polyline (world) of length L from A (the butt), leaving along u, down to the table (z_lay), a quadratic
    Bezier on the table to the point in front of the plug, then up to Pend (the plug end). The Bezier's control point
    is pushed sideways (sign `side`) until the length is L."""
    a1 = A + 0.02 * u
    a2 = np.array([a1[0] + 0.02 * u[0], a1[1] + 0.02 * u[1], z_lay])
    q1 = Pend + 0.03 * n_out
    q2 = np.array([q1[0], q1[1], z_lay])
    q2 = q2 + 0.03 * n_out
    d = q2[:2] - a2[:2]
    nrm = np.array([d[1], -d[0]]) / max(np.linalg.norm(d), 1e-9) * side

    def build(s):
        c = 0.5 * (a2[:2] + q2[:2]) + s * nrm
        t = np.linspace(0, 1, 200)[:, None]
        B = (1 - t) ** 2 * a2[:2] + 2 * (1 - t) * t * c + t ** 2 * q2[:2]
        Bz = np.column_stack([B, np.full(len(B), z_lay)])
        rise = np.linspace(q2, q1, 12)[1:]
        top = np.linspace(q1, Pend, 6)[1:]
        return np.vstack([A, a1, a2, Bz[1:], rise, top])

    def length(P):
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())

    lo, hi = 0.0, 1.0
    if length(build(0.0)) > L:
        raise ValueError(f"cord too short: needs {length(build(0.0)):.3f} m > {L:.3f} m")
    while length(build(hi)) < L:
        hi *= 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if length(build(mid)) < L else (lo, mid)
    return build(0.5 * (lo + hi))


def cord_path_hang(A: np.ndarray, u: np.ndarray, Pend: np.ndarray, n_out: np.ndarray, z_lay: float, L: float,
                   side: float, edge_y: float, x_up: float, z_top: float, z_face: float) -> np.ndarray:
    """2026-12-06 (hair_dryer v5, opt-in cord_rest "hang"): the butt overhangs the table's near edge (y = edge_y).
    The cord leaves the butt along u, drops straight down, runs back to the edge's front face at x = x_up, climbs the
    face onto the table and goes on the table (a quadratic Bezier, bowed by `side`) to the point in front of the plug,
    then up to Pend. The drop depth takes up the length L (a real cord's slack hangs off a vanity's edge)."""
    a1 = A + 0.015 * u
    yf = edge_y - 0.0035 - 0.003                                # in front of the table's front face
    q1 = Pend + 0.03 * n_out
    q2 = np.array([q1[0], q1[1], z_lay]) + 0.03 * n_out
    t0 = np.array([x_up, edge_y + 0.012, z_lay])               # on the table, just past the edge
    d = q2[:2] - t0[:2]
    nrm = np.array([d[1], -d[0]]) / max(np.linalg.norm(d), 1e-9) * side
    c = 0.5 * (t0[:2] + q2[:2]) + 0.03 * nrm
    t = np.linspace(0, 1, 100)[:, None]
    B = (1 - t) ** 2 * t0[:2] + 2 * (1 - t) * t * c + t ** 2 * q2[:2]
    tail = np.vstack([np.column_stack([B, np.full(len(B), z_lay)])[1:], np.linspace(q2, q1, 12)[1:], np.linspace(q1, Pend, 6)[1:]])

    def build(h):
        zb = z_face - h
        return np.vstack([A, a1, [a1[0], a1[1], zb], [x_up, yf, zb], [x_up, yf, z_top], t0, tail])

    def length(P):
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())

    lo, hi = 0.0, 2.0
    if length(build(0.0)) > L:
        raise ValueError(f"cord too short for the hang: needs {length(build(0.0)):.3f} m > {L:.3f} m")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if length(build(mid)) < L else (lo, mid)
    return build(0.5 * (lo + hi))


def resample(P: np.ndarray, n: int) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, P[:, k]) for k in range(3)])


@register("a29_hair_dryer_set")
def build_hair_dryer_set(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**DEFAULTS, **(params or {})}
    plug, outlet = p["plug_name"], p["outlet_name"]
    ph = PLUG_HALF if p.get("plug_half") is None else tuple(float(v) for v in p["plug_half"])
    y_plug = -0.006 - 0.0005 - ph[1]                           # plug body centre (outlet frame) when seated
    exit_d = (y_plug + ph[1] + BL) + 0.006                     # = EXIT_D for any body depth
    m_plug_body = 0.026 if p.get("plug_mass") is None else float(p["plug_mass"])
    o = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    zt = float(ctx.table_top_z if ctx.table_top_z is not None else o[2])
    o = np.array([o[0], o[1], zt])
    q = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat)
    Rd = quat_to_mat(q)
    # ---- dryer (catalog frame) -----------------------------------------------------------------------------------
    rb, hb, rg, hg = p["barrel_r"], p["barrel_half"], p["grip_r"], p["grip_half"]
    gx, gy, gz = p["grip_x"], p["grip_y"], p["grip_z"]
    R = p["cord_r"]
    butt_l = np.array([gx, gy + hg + rg, gz])                   # grip axis end (the cap's tip)
    v0_l = butt_l + np.array([0.0, R + 0.001, 0.0])             # cord vertex 0 (pinned), just off the cap
    A = o + Rd @ v0_l
    u = Rd @ np.array([0.0, 1.0, 0.0])
    # ---- outlet + plug (outlet frame: y into the wall) ------------------------------------------------------------
    qo = _yawq(float(p["outlet_yaw_deg"]))
    Ro = quat_to_mat(qo)
    oc = np.array([p["outlet_pos"][0], p["outlet_pos"][1], zt + float(p["outlet_height"])])
    n_out = Ro @ np.array([0.0, -1.0, 0.0])                     # face normal toward the room
    plug_c = oc + Ro @ np.array([0.0, y_plug, 0.0])
    anchor_l = np.array([0.0, -ph[1] - R - 0.0005, 0.0])  # cord end behind the plug's back face (plug frame)
    Pend = plug_c + Ro @ anchor_l
    # ---- cord: rest shape laid on the table, equal segments ------------------------------------------------------
    L = float(p["cord_length"])
    n = int(round(L / float(p["cord_seg"]))) + 1
    side = float(p.get("cord_side", 1.0))
    plug_q = qo
    if p.get("cord_initial", "plugged") == "wrapped":        # RIG ONLY (scene_rig.py stow): the dryer lifted, the cord
        # wound `wrap_turns` times round the grip from the butt, the rest down to the table and along +x, the plug
        # lying on the table at its end (not in the outlet)
        lift = float(p.get("lift", 0.10))
        o = o + np.array([0.0, 0.0, lift])
        A = o + Rd @ v0_l
        rh = rg + R + float(p.get("wrap_gap", 0.002))
        th = np.linspace(0, 2 * np.pi * float(p.get("wrap_turns", 2.0)), 400)
        yy = gy + hg - 0.006 - th / (2 * np.pi) * 0.009
        hel_l = np.column_stack([gx + rh * np.cos(th), yy, gz + rh * np.sin(th)])
        hel = o + hel_l @ Rd.T
        e = hel[-1]
        z_lay = zt + R + 0.0005
        down = np.array([e[0], e[1], z_lay])
        used = float(np.linalg.norm(hel[0] - A) + np.linalg.norm(np.diff(hel, axis=0), axis=1).sum()
                     + np.linalg.norm(down - e))
        w = np.array([1.0, 0.0, 0.0])
        rest = max(L - used, 0.02)
        Pend = down + rest * w
        dense = np.vstack([A, hel, down, np.linspace(down, Pend, 50)[1:]])
        plug_q = _yawq(-90.0)                                  # plug +y (blades) along +x, away from the cord
        plug_c = Pend + quat_to_mat(plug_q) @ (-anchor_l)
        plug_c[2] = zt + ph[2]
        Pend = plug_c + quat_to_mat(plug_q) @ anchor_l
        dense[-1] = Pend
    elif p.get("cord_rest") == "hang":                        # opt-in (hair_dryer v5): slack hangs off the edge
        ey = float(p.get("hang_edge_y", 0.0))
        dense = cord_path_hang(A, u, Pend, n_out, zt + R + 0.0005, L, side, ey,
                               float(p.get("hang_x", A[0] + 0.05)), zt + R + 0.0015,
                               zt - float(p.get("hang_face", 0.03)))
    else:
        dense = cord_path(A, u, Pend, n_out, zt + R + 0.0005, L, side)
    pts_w = resample(dense, n)
    pts_l = (pts_w - o) @ Rd                                    # flexcomp points are in the parent (dryer) frame
    cord = f"{name}_cord"
    el = " ".join(f"{i} {i + 1}" for i in range(n - 1))
    flex = (f'<flexcomp name="{cord}" type="direct" dim="1" point="{" ".join(f"{v:.6f}" for v in pts_l.ravel())}" '
            f'element="{el}" radius="{f(R)}" mass="{f(p["cord_mass"])}" rgba="0.12 0.12 0.12 1"><edge {CORD_EDGE}/>'
            f'<contact {CORD_CON} friction="{f(p["cord_friction"])} 0.005 0.0001" selfcollide="none"/><pin id="0"/>'
            f'</flexcomp>')
    rgba = 'rgba="0.55 0.2 0.45 1"'
    dryer = (f'<body name="{name}" pos="{fv(o)}" quat="{fv(q)}"><freejoint name="{name}_free"/>'
             f'<geom name="{name}_barrel" type="capsule" fromto="{fv((-hb, 0, rb))} {fv((hb, 0, rb))}" size="{f(rb)}" '
             f'mass="{f(p["m_barrel"])}" {PROP} {OBJ_BITS} {rgba}/>'
             f'<geom name="{name}_grip" type="capsule" fromto="{fv((gx, gy - hg, gz))} {fv((gx, gy + hg, gz))}" '
             f'size="{f(rg)}" mass="{f(p["m_grip"])}" {PROP} {OBJ_BITS} {rgba}/>{flex}</body>')
    blades = "".join(f'<geom name="{plug}_blade{i}" type="box" pos="{fv((sx, ph[1] + BL / 2, 0))}" '
                     f'size="{fv((BT / 2, BL / 2, BW / 2))}" mass="0.002" {BLADE_CON} {OBJ_BITS} rgba="0.8 0.7 0.3 1"/>'
                     for i, sx in enumerate((-SP / 2, SP / 2)))
    plug_xml = (f'<body name="{plug}" pos="{fv(plug_c)}" quat="{fv(plug_q)}"><freejoint name="{plug}_free"/>'
                f'<geom name="{plug}_body" type="box" size="{fv(ph)}" mass="{f(m_plug_body)}" {PROP} {OBJ_BITS} '
                f'rgba="0.1 0.1 0.1 1"/>{blades}</body>')
    outlet_body = f'<body name="{outlet}" pos="{fv(oc)}" quat="{fv(qo)}">{outlet_xml(outlet, p)}</body>'
    last = f"{cord}_{n - 1}"
    equality = (f'<connect name="{name}_cordplug" body1="{plug}" body2="{last}" anchor="{fv(anchor_l)}" '
                f'solref="0.004 1"/>')
    contact = f'<exclude body1="{plug}" body2="{last}"/>'
    # ---- constants ------------------------------------------------------------------------------------------------
    grip_a_l = [gx, gy - hg, gz]
    grip_b_l = [gx, gy + hg, gz]
    seg = np.linalg.norm(np.diff(pts_w, axis=0), axis=1)
    c_dryer = {
        "kind": "hair_dryer", "entity": name, "catalog": "hair_dryer", "mass": float(p["m_barrel"] + p["m_grip"]),
        "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
        "frame": "catalog hair_dryer: lying on its side, origin under the barrel, x along the barrel (+x = nozzle), "
                 "the grip along +y",
        "barrel": {"r": rb, "half": hb, "axis_local": [1, 0, 0], "centre_local": [0, 0, rb]},
        "grip": {"r": rg, "half": hg, "a_local": grip_a_l, "b_local": grip_b_l, "axis_local": [0, 1, 0]},
        "aabb": [[-hb - rb, -rb, 0.0], [hb + rb, gy + hg + rg, 2 * rb]],
        "cord": {"flex": cord, "entity": cord, "nodes": n, "length": L, "segment_rest_m": [float(seg.min()), float(seg.max())],
                 "radius": R, "mass": float(p["cord_mass"]), "root_vertex": 0, "plug_vertex": n - 1,
                 "root_local": v0_l.tolist(), "extra_key": f"{cord}_verts",
                 "model_limit": "inextensible edges with light vertices: stretches under tension (cord probe: "
                                "0.7 / 34 / 197 mm at 1 / 5 / 15 N pulled through the cord)"},
        "coupling": f"equality connect {name}_cordplug: the cord's last vertex to the plug (molded-in cord, "
                    "object-internal); vertex 0 pinned in the dryer body (the cord leaves the grip's butt)",
        "parts": [name],
        "params": {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in p.items()
                   if not (k in ("plug_half", "plug_mass") and v is None)},
        "refs": ["conair_256", "nema_wd6_1_15", "ul_498_withdrawal"],
    }
    c_plug = {
        "kind": "nema_1_15_plug", "entity": plug, "mass": 0.03 if p.get("plug_mass") is None else float(m_plug_body + 0.004), "up_axis": [0, 0, 1],
        "frame": "outlet frame orientation: y = along the blades (into the outlet), z up when seated",
        "aabb": [[-ph[0], -ph[1], -ph[2]], [ph[0], ph[1] + BL, ph[2]]],
        "body_half": list(ph), "blade": {"length": BL, "width": BW, "thickness": BT, "spacing": SP},
        "seated_pos": plug_c.tolist(), "seated_quat": qo.tolist(), "outlet": outlet,
        "exit_d": float(exit_d), "pull_axis_world": n_out.tolist(),
        "note": "withdrawal d = (p - seated_pos) . pull_axis_world; the blades clear the face plate at d >= exit_d",
    }
    c_outlet = {
        "kind": "receptacle_box", "entity": outlet, "face_centre": oc.tolist(), "face_normal_world": n_out.tolist(),
        "quat": qo.tolist(), "height_above_table": float(p["outlet_height"]),
        "leaf_k_N_per_m": float(p["leaf_k"]), "leaf_preload_N": float(p["leaf_preload"]), "blade_mu": MU_BLADE,
        "withdrawal_N_rig": [15.2, 15.6],
        "aabb_world": [(oc + np.array([-0.035, 0, 0]) - np.array([0, 0, p["outlet_height"]])).tolist(),
                       (oc + np.array([0.035, 0, 0.038])).tolist()],
        "parts": [outlet],
    }
    return ObjectParts(name=name, worldbody=dryer + plug_xml + outlet_body, equality=equality, contact=contact,
                       entities={name: [name], plug: [plug], outlet: [outlet, f"{outlet}_leaf0", f"{outlet}_leaf1"],
                                 cord: []},
                       object_frames={name: name, plug: plug, outlet: outlet},
                       constants={name: c_dryer, plug: c_plug, outlet: c_outlet}, hooks=[VertsHook(cord)])
