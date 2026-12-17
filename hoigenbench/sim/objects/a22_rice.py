"""`a22_rice_canister` and `a22_pot`: a lidded rice canister holding a settled bed of frictional rice stand-ins with a
1-cup measuring cup resting on it, and an open saucepan that holds the poured rice (ADL-051
"Measure a cup of rice into a pot", tasks/rice_to_pot). New file; scene.py discovers it.

    - name: canister
      type: a22_rice_canister
      on_table: [-0.16, 0.20]       # the middle of the canister's FRONT face on the table top (lidded_box's frame)
      params: {}
    - name: pot
      type: a22_pot
      pos: [0.10, 0.22, 0.78]       # the centre of the pot's base (on the cooktop's burner)
      params: {}

a22_rice_canister (one builder, so a start that moves the canister moves its rice and the cup with it):
  * the CANISTER: the `lidded_box` CALLED UNCHANGED (static open box; lid on a hinge along the top back edge with
    the lid-holds-position frictionloss; LidHook -> extra `<name>_q`). Entities `<name>` (lid) and `<name>_box`.
    ADL-051 was one of the bins lidded_box was written for (its docstring).
  * the RICE: `count` rigid spheres on free joints (`rice_pNNN`, entity "rice", logged in log["particles"] in this
    order), frictional (condim 3), priority 2 (particles.py's water attributes with friction), bitmask contype 2 /
    conaffinity 3 (they meet every contype-1 geom: furniture, the canister, the body; and the cup / pot below).
  * the CUP (`<cup>`, entity and object frame `<cup>`): the grasp catalog's measuring_cup_1cup (every part, size and
    pose from catalog.yaml: a 16-sided 1.5 mm wall, floor and flat handle; frame origin at the centre of the base, z
    up, handle on +x), one free body, bitmask contype 16 / conaffinity 19 (grasp_object's prop bits 16 / 17 plus bit 2:
    the rice). Mass 0.091 kg (the catalog) with an explicit inertia (a thin cup shell: derived).
  The bed and the cup's pose are a SETTLED configuration computed once by a standalone simulation (the canister's
  floor and walls + the rice, then the cup dropped upright on the bed in the back-left corner, its handle along the
  diagonal toward the front-right corner, i.e. toward the person's right hand) under the scene's solver options and cached in data/ (key = every input).
  Nothing acts on any of it: no hook beyond the lid's angle report.

a22_pot: the grasp catalog's saucepan_2qt (every part from catalog.yaml: floor, 20-sided 3 mm wall, stick handle on
  +x; frame origin at the centre of the base, z up), one free body with the same particle-meeting bits, mass 0.857 kg
  (the catalog). It differs from `grasp_object` only in the bitmask (grasp_object's props do not meet particles).

Numbers ([V] read on the source, [D] derived, [E] estimate, [C] chosen, [U] unverified):
  canister 0.162 x 0.137 x 0.15 m outer, 6 mm walls (interior 0.150 x 0.125 x 0.144) [E: countertop rice / dry-food
    canisters of 2.5-5 L are ~0.15-0.20 m square, 0.15-0.30 m tall (retail listings, U); sized so the 1-cup measure
    fits on the bed with its handle along the diagonal and the bed stays within seated reach]
  rice: spheres of radius 5 mm (10 mm) [C: a stand-in; real grains are ~6-7 x 2 mm (long-grain milled rice, U), 2.5x
    finer than the solver can afford here: ~1000 spheres cost 17-30 ms/step (rice rig);
    text.md adaptation 2]; grain density 1450 kg/m3 [V-cit: milled rice kernel density 1.4-1.5 g/cm3, U] -> 0.76 g a
    sphere [D]; friction 0.7 [E: angle of repose of milled rice ~30-37 deg, tan = 0.58-0.75, U]; contact solref /
    solimp particles.py's stiff contacts.
  count 1000 [C: a bed ~5.5 cm deep in this canister, deeper than the cup (4.8 cm) so a scoop can fill it]
  cup / pot: the catalog's numbers (measuring_cup_1cup refs tablecraft_724d + estimates; saucepan_2qt hestan_2qt).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from . import particles as P
from ._geom import f, fv, quat_mul, quat_to_mat, quat_z
from .base import BuildContext, ObjectParts, register
from .lidded_box import BOX_CONTACT, build_lidded_box

RICE: dict[str, Any] = {
    "radius": 0.005, "friction": 0.7, "condim": 3, "solref": (0.004, 1.0), "solimp": (0.95, 0.99, 0.001),
    "margin": 0.0, "rgba": (0.96, 0.94, 0.86, 1.0), "density": 1450.0,
}
DEFAULTS: dict[str, Any] = {
    "width": 0.162, "depth": 0.137, "height": 0.15, "wall": 0.006,
    "count": 1000, "seed": 0, "entity": "rice", "cup_name": "cup", "rice": {},
    # opt-in: cup_handle {kind: bar, r, length, rise_deg} = bar_handle_entry ({kind: none} = no
    # handle); cup_start
    # {xy: [x, y] (canister frame, on the support plane beside the canister), yaw_deg} = the cup starts OUTSIDE the
    # canister, upright on the table (the bed is settled without it)
    "cup_handle": None, "cup_start": None,
    # opt-in: cup_body {r_bottom, r_top, rim_z} (outer radii, m) = the same 16-sided 1.5 mm
    # stainless wall + 2 mm floor re-drawn at a taller, narrower size (cup_body_entry); None = the catalog bowl
    "cup_body": None,
}
CUP_CATALOG, POT_CATALOG = "measuring_cup_1cup", "saucepan_2qt"
CUP_MASS, POT_MASS = 0.091, 0.857            # kg, the catalog entries' `mass`
CUP_INERTIA = (1.0e-4, 1.2e-4, 1.7e-4)       # D: thin shell r 0.043 m, h 0.048 m, 0.091 kg (+ the handle's offset)
POT_INERTIA = (3.2e-3, 5.0e-3, 4.6e-3)       # D: thin shell r 0.088 m, h 0.076 m + a 0.16 m stick handle, 0.857 kg
PROP_BITS = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
             'contype="16" conaffinity="19" group="0"')
SETTLE_OPTION = ('timestep="0.002" integrator="implicitfast" solver="CG" iterations="100" ls_iterations="50" '
                 'tolerance="1e-8" cone="elliptic" impratio="10" noslip_iterations="10"')
REFS = ["lidded_box called unchanged for the canister", "grasp catalog measuring_cup_1cup / saucepan_2qt geometry",
        "milled rice kernel density 1.4-1.5 g/cm3 (U)", "angle of repose of milled rice ~30-37 deg (U)"]


def catalog_entry(name: str) -> dict:
    from hoigenbench.grasp.api import catalog_object
    return dict(catalog_object(name))


BAR_HANDLE: dict[str, Any] = {"r": 0.011, "length": 0.085, "rise_deg": 0.0}


def bar_handle_entry(entry: dict, spec: dict | None) -> dict:
    """Opt-in (2026-11-26): the same cup bowl with a ROUND BAR handle instead of the flat 3 mm
    strip - a moulded 'soft-grip' measuring-cup handle, a product variant (r 11 mm = a20_kibble's scoop handle, 22 mm
    across [E: listings, U]; total reach from the rim inside the catalog's size_range handle_length 0.08-0.13 m).
    A capsule whose top line is level with the rim, its inner end tangent to the wall's outside, along +x, rising
    `rise_deg`. spec None / kind != "bar": the entry is returned unchanged (the default scenes stay byte-identical).
    Mass and inertia are kept (a hollow handle, ~10 g either way) [E]."""
    import copy
    if spec and str(spec.get("kind", "bar")) == "none":
        # Opt-in (2026-12-04): a HANDLE-LESS 1-cup measure (a rice-cooker style cup, held
        # around its body): the catalog bowl with its handle part dropped; interior, mass and inertia kept [C/E].
        e = copy.deepcopy(entry)
        e["parts"] = [prt for prt in e["parts"] if prt["name"] != "handle"]
        e["name"] = f'{entry["name"]}+no_handle'
        return e
    if not spec or str(spec.get("kind", "bar")) != "bar":
        return entry
    sp = {**BAR_HANDLE, **{k: v for k, v in spec.items() if k != "kind"}}
    r, L, rise = float(sp["r"]), float(sp["length"]), math.radians(float(sp["rise_deg"]))
    R_out = float(entry["round_profile"]["points"][-1][1])
    rim = float(entry["round_profile"]["points"][-1][0])
    half = 0.5 * (L - 2 * r)                      # capsule half length; L = wall to tip
    u = np.array([math.cos(rise), 0.0, math.sin(rise)])
    a = np.array([R_out + r, 0.0, rim - r])
    c = a + half * u
    th = 0.5 * (math.pi / 2 - rise)               # about +y: z -> u
    e = copy.deepcopy(entry)
    for prt in e["parts"]:
        if prt["name"] == "handle":
            prt.update({"primitive": "capsule", "size": [r, float(half)], "pos": [float(v) for v in c],
                        "quat": [math.cos(th), 0.0, math.sin(th), 0.0], "kind": "bar",
                        "a": [float(v) for v in a], "b": [float(v) for v in a + 2 * half * u]})
    e["name"] = f'{entry["name"]}+bar_handle'
    return e


def cup_body_entry(entry: dict, spec: dict | None) -> dict:
    """Opt-in (2026-12-04): the catalog cup's wall (16 boxes, wall thickness, 7.5 % chord
    overlap, slant) and floor re-drawn for outer radii r_bottom / r_top and rim height rim_z (a taller, narrower 1-cup
    measure: rice-cooker cup proportions, diameter ~ height; V_rim kept by the caller's choice of rim_z). spec None:
    the entry is returned unchanged. With the catalog's own numbers it reproduces the catalog parts (to 1e-5 m)."""
    import copy
    if not spec:
        return entry
    rb, rt, H = float(spec["r_bottom"]), float(spec["r_top"]), float(spec["rim_z"])
    e = copy.deepcopy(entry)
    rp = e["round_profile"]
    w = float(rp.get("wall", 0.0015))
    rp["points"] = [[0.0, rb], [H, rt]]
    fl = [prt for prt in e["parts"] if prt["name"] == "floor"][0]
    fl["size"] = [rb, float(fl["size"][1])]
    walls = sorted([prt for prt in e["parts"] if prt["name"].startswith("wall_")], key=lambda q: int(q["name"][5:]))
    n = len(walls)
    rmid = 0.5 * (rb + rt) - 0.5 * w
    tilt = math.atan2(rt - rb, H)
    hh = 0.5 * math.hypot(H, rt - rb)
    half_chord = (0.5 * (rb + rt)) * math.tan(math.pi / n) * 1.075
    for k, prt in enumerate(walls):
        a = 2 * math.pi * k / n
        qz = np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])
        qy = np.array([math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0])
        q = quat_mul(qz, qy)
        prt["size"] = [0.5 * w, half_chord, hh]
        prt["pos"] = [rmid * math.cos(a), rmid * math.sin(a), 0.5 * H + 0.5 * w * math.sin(tilt)]
        prt["quat"] = [float(v) for v in q]
    e["name"] = f'{entry["name"]}+body_{rb * 2e3:.0f}x{H * 1e3:.0f}'
    return e


def inner_profile(entry: dict) -> list[list[float]]:
    """[[z, r], ...] of the open interior (object frame): the catalog's round_profile less its wall, above the floor."""
    rp = entry["round_profile"]
    w = float(rp.get("wall", 0.0))
    floor_top = max(float(p["pos"][2]) + float(p["size"][1]) for p in entry["parts"] if p["name"] == "floor")
    pts = [[float(z), float(r) - w] for z, r in rp["points"]]
    pts[0][0] = max(pts[0][0], floor_top)
    return pts


def profile_volume(pts) -> float:
    v = 0.0
    for (z0, r0), (z1, r1) in zip(pts[:-1], pts[1:]):
        v += math.pi * (z1 - z0) * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0
    return v


def vessel_body_xml(name: str, entry: dict, mass: float, inertia, pos, quat, joint: bool = True) -> str:
    """One free body from a catalog entry's parts (catalog sizes / poses), particle-meeting prop bits."""
    pts = inner_profile(entry)
    com_z = 0.5 * pts[-1][0]
    out = [f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">']
    if joint:
        out.append(f'<freejoint name="{name}_free"/>')
    out.append(f'<inertial pos="0 0 {f(com_z)}" mass="{f(mass)}" diaginertia="{fv(inertia)}"/>')
    rgba = "0.78 0.79 0.81 1"
    for p in entry["parts"]:
        out.append(f'<geom name="{name}_{p["name"]}" type="{p["primitive"]}" size="{fv(p["size"])}" '
                   f'pos="{fv(p.get("pos", (0, 0, 0)))}" quat="{fv(p.get("quat", (1, 0, 0, 0)))}" {PROP_BITS} '
                   f'rgba="{rgba}"/>')
    out.append("</body>")
    return "".join(out)


def vessel_constants(name: str, entry: dict, mass: float, kind: str, builder: str) -> dict:
    pts = inner_profile(entry)
    hs = [p for p in entry["parts"] if p["name"] == "handle"]
    if not hs:                                    # the handle-less cup (cup_handle kind none)
        return {"entity": name, "kind": kind, "builder": builder, "catalog": entry["name"], "mass": float(mass),
                "interior_profile": pts, "rim_z": float(pts[-1][0]), "V_rim": profile_volume(pts), "handle": None,
                "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
                "radius": float(entry["round_profile"]["points"][-1][1]), "height": float(pts[-1][0])}
    handle = hs[0]
    return {"entity": name, "kind": kind, "builder": builder, "catalog": entry["name"], "mass": float(mass),
            "interior_profile": pts, "rim_z": float(pts[-1][0]), "V_rim": profile_volume(pts),
            "handle": {"pos": [float(v) for v in handle["pos"]], "size": [float(v) for v in handle["size"]],
                       "quat": [float(v) for v in handle.get("quat", (1, 0, 0, 0))],
                       **({"kind": "bar", "a": handle["a"], "b": handle["b"], "r": float(handle["size"][0])}
                          if handle.get("kind") == "bar" else {})},
            "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
            "radius": float(entry["round_profile"]["points"][-1][1]), "height": float(pts[-1][0])}


def _canister_geoms(W, D, H, t) -> str:
    """The canister's floor and walls as world geoms (canister frame = world), tall walls for the loose start."""
    hz = max(H, 0.5)
    g = [((0, D / 2, t / 2), (W / 2, D / 2, t / 2)), ((0, t / 2, hz / 2), (W / 2, t / 2, hz / 2)),
         ((0, D - t / 2, hz / 2), (W / 2, t / 2, hz / 2)), ((-W / 2 + t / 2, D / 2, hz / 2), (t / 2, D / 2, hz / 2)),
         ((W / 2 - t / 2, D / 2, hz / 2), (t / 2, D / 2, hz / 2))]
    return "".join(f'<geom type="box" pos="{fv(c)}" size="{fv(h)}" {BOX_CONTACT}/>' for c, h in g)


def random_in_box(n: int, r: float, lo, hi, packing: float = 0.25, rng=None) -> np.ndarray:
    """`n` non-overlapping sphere centres placed at random (loose) in [lo, hi] (xy), growing upward from lo[2]
    (a20_kibble.random_in_box, copied so this module does not depend on another builder's file)."""
    rng = rng or np.random.default_rng(0)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ax, ay = hi[0] - lo[0] - 2.1 * r, hi[1] - lo[1] - 2.1 * r
    height = n * (4.0 / 3.0 * math.pi * r ** 3) / (packing * ax * ay)
    pts: list[np.ndarray] = []
    d2 = (2.04 * r) ** 2
    tries = 0
    while len(pts) < n:
        tries += 1
        if tries > 300 * n:
            height *= 1.2
            tries = 0
        q = np.array([lo[0] + 1.05 * r + rng.uniform(0, ax), lo[1] + 1.05 * r + rng.uniform(0, ay),
                      lo[2] + 1.02 * r + rng.uniform(0, height)])
        if pts and np.min(np.sum((np.asarray(pts) - q) ** 2, axis=1)) < d2:
            continue
        pts.append(q)
    out = np.asarray(pts)
    return out[np.argsort(out[:, 2])]


def _rice_xml(names, pos, mass, rp) -> str:
    return P.particle_bodies_xml(names, pos, mass, {k: rp[k] for k in ("radius", "friction", "condim", "solref",
                                                                       "solimp", "margin", "rgba")})


def cup_rest_xy(W, D, t, entry) -> tuple[float, float, float]:
    """The cup's resting place: its rim circle in the back-left interior corner (5 mm clear of both walls), the
    handle along the diagonal toward the front-right corner (toward the person's right hand)."""
    R = float(entry["round_profile"]["points"][-1][1]) + 0.005
    x = -W / 2 + t + R
    y = D - t - R
    yaw = math.degrees(math.atan2(t - y, (W / 2 - t) - x))
    return x, y, yaw


def settle_canister(W, D, H, t, n, rp, mass, entry, seed, seconds=(3.0, 2.0), cup_out=False) -> dict:
    import mujoco
    r = float(rp["radius"])
    init = random_in_box(n, r, (-W / 2 + t, t, t), (W / 2 - t, D - t, H), rng=np.random.default_rng(seed))
    names = P.particle_names("s", n)

    def run(xml, steps):
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        for k in range(steps):
            mujoco.mj_step(m, d)
            if k > steps * 0.6:
                d.qvel[:] *= 0.98
        return m, d

    head = f'<mujoco><option {SETTLE_OPTION}/><size memory="1G"/><worldbody>{_canister_geoms(W, D, H, t)}'
    _, d1 = run(head + _rice_xml(names, init, mass, rp) + "</worldbody></mujoco>", int(seconds[0] / 0.002))
    pos1 = d1.qpos.reshape(-1, 7)[:, :3].copy()
    cx, cy, yaw = cup_rest_xy(W, D, t, entry)
    near = np.hypot(pos1[:, 0] - cx, pos1[:, 1] - cy) < 0.06
    z0 = float(pos1[near, 2].max() if near.any() else pos1[:, 2].max()) + r + 0.004
    cq = quat_z(math.radians(yaw))
    if cup_out:                               # the bed alone, settled for the same time; the caller places the cup
        _, d2 = run(head + _rice_xml(names, pos1, mass, rp) + "</worldbody></mujoco>", int(seconds[1] / 0.002))
        q = d2.qpos.reshape(-1)
        return {"pos": q[:7 * n].reshape(-1, 7)[:, :3].copy(), "cup": np.array([0, 0, 0, 1.0, 0, 0, 0]),
                "info": {"vmax_end": float(np.abs(d2.qvel).max()), "ncon": int(d2.ncon), "cup_out": True}}
    xml2 = (head + _rice_xml(names, pos1, mass, rp)
            + vessel_body_xml("cup", entry, CUP_MASS, CUP_INERTIA, (cx, cy, z0), cq) + "</worldbody></mujoco>")
    _, d2 = run(xml2, int(seconds[1] / 0.002))
    q = d2.qpos.reshape(-1)
    return {"pos": q[:7 * n].reshape(-1, 7)[:, :3].copy(), "cup": q[7 * n:7 * n + 7].copy(),
            "info": {"vmax_end": float(np.abs(d2.qvel).max()), "ncon": int(d2.ncon), "z_drop": z0, "yaw": yaw}}


def _cached_settle(key: dict, fn) -> dict:
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:12]
    path = P.DATA_DIR / f"a22_rice_{h}.npz"
    if path.exists():
        with np.load(path) as z:
            return {"pos": z["pos"].copy(), "cup": z["cup"].copy(), "info": json.loads(str(z["info"]))}
    res = fn()
    P._atomic_save(path, pos=res["pos"], cup=res["cup"], key=json.dumps(key, sort_keys=True, default=float),
                   info=json.dumps(res["info"]))
    return res


def _pose(ctx):
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    return p0, q0 / np.linalg.norm(q0)


@register("a22_rice_canister")
def build_rice_canister(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DEFAULTS, **(params or {})}
    rp = {**RICE, **(d.get("rice") or {})}
    W, D, H, t = float(d["width"]), float(d["depth"]), float(d["height"]), float(d["wall"])
    box_params = {k: v for k, v in d.items() if k not in DEFAULTS or k in ("width", "depth", "height", "wall")}
    parts = build_lidded_box(name, box_params, ctx)
    if d.get("lid_start_deg") is not None:      # opt-in: the lid starts open at this hinge angle (held
        parts.init_qpos[f"{name}_hinge"] = [math.radians(float(d["lid_start_deg"]))]   # by its frictionloss)
    entry = cup_body_entry(bar_handle_entry(catalog_entry(CUP_CATALOG), d.get("cup_handle")), d.get("cup_body"))
    inertia = CUP_INERTIA
    if d.get("cup_body"):                         # thin shell of the re-drawn body (wall + floor), 0.091 kg [D]
        rb_, H_ = 0.5 * sum(entry["round_profile"]["points"][i][1] for i in (0, 1)), float(entry["round_profile"]["points"][-1][0])
        aw, af = 2 * math.pi * rb_ * H_, math.pi * rb_ ** 2
        mw, mf = CUP_MASS * aw / (aw + af), CUP_MASS * af / (aw + af)
        zc_ = (mw * H_ / 2) / CUP_MASS
        izz = mw * rb_ ** 2 + mf * rb_ ** 2 / 2
        ixx = mw * (rb_ ** 2 / 2 + H_ ** 2 / 3) + mf * rb_ ** 2 / 4 - CUP_MASS * zc_ ** 2
        inertia = (round(ixx, 7), round(ixx, 7), round(izz, 7))
    n, r = int(d["count"]), float(rp["radius"])
    mass = float(rp["density"]) * 4.0 / 3.0 * math.pi * r ** 3
    key = {"v": 1, "W": W, "D": D, "H": H, "t": t, "n": n, "rp": {k: v for k, v in rp.items() if k != "rgba"},
           "mass": mass, "cup": [entry["parts"], CUP_MASS, inertia], "seed": int(d["seed"]), "opt": SETTLE_OPTION}
    start = d.get("cup_start")
    if start:
        key["cup_out"] = True                 # the bed settled with the cup held far above it (no dent in the bed)
    res = _cached_settle(key, lambda: settle_canister(W, D, H, t, n, rp, mass, entry, int(d["seed"]),
                                                      cup_out=bool(start)))
    if start:                                 # upright on the support plane (canister frame z 0), 0.5 mm above it
        yw = math.radians(float(start.get("yaw_deg", 0.0)))
        res = {**res, "cup": np.array([float(start["xy"][0]), float(start["xy"][1]), 0.0005,
                                       math.cos(yw / 2), 0.0, 0.0, math.sin(yw / 2)])}
    p0, q0 = _pose(ctx)
    R0 = quat_to_mat(q0)
    world = p0 + res["pos"] @ R0.T
    ent, cname = str(d["entity"]), str(d["cup_name"])
    names = P.particle_names(ent, n)
    c_pos = p0 + R0 @ res["cup"][:3]
    c_quat = quat_mul(q0, res["cup"][3:7])
    c_quat = c_quat / np.linalg.norm(c_quat)
    parts.worldbody += ("\n" + _rice_xml(names, world, mass, rp) + "\n"
                        + vessel_body_xml(cname, entry, CUP_MASS, inertia, c_pos, c_quat))
    parts.entities[ent] = names
    parts.entities[cname] = [cname]
    parts.object_frames[cname] = cname
    parts.particles = names
    parts.unlogged_self_contacts = names
    parts.init_qpos.update({nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for nm, x in zip(names, world)})
    parts.init_qpos[f"{cname}_free"] = [float(v) for v in c_pos] + [float(v) for v in c_quat]
    top = float(np.sort(res["pos"][:, 2])[-max(1, n // 20):].mean())
    v_p = (W - 2 * t) * (D - 2 * t) * (top + 0.5 * r - t) / n     # bulk volume per sphere in the canister [D]
    cc = vessel_constants(cname, entry, CUP_MASS, "measuring_cup", "a22_rice_canister")
    cc["level_count_geom"] = int(round(cc["V_rim"] / v_p))
    c = parts.constants[name]
    c.update({"kind": "rice_canister", "builder": "a22_rice_canister",
              "particles": {"entity": ent, "N": n, "radius": r, "mass_each": round(mass, 9), "v_p": round(v_p, 9),
                            "friction": float(rp["friction"]), "condim": int(rp["condim"])},
              "bed_top_world": float(p0[2] + top), "settle": res["info"], "refs": list(c.get("refs", [])) + REFS})
    parts.constants[cname] = cc
    parts.constants["_top"] = {"particles": {"entity": ent, "N": n, "radius": r, "v_p": round(v_p, 9),
                                             "mass_each": round(mass, 9), "source": "a22_rice_canister"}}
    return parts


@register("a22_pot")
def build_pot(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    entry = catalog_entry(POT_CATALOG)
    p0, q0 = _pose(ctx)
    parts = ObjectParts(name=name)
    parts.worldbody = vessel_body_xml(name, entry, POT_MASS, POT_INERTIA, p0, q0)
    parts.entities[name] = [name]
    parts.object_frames[name] = name
    parts.init_qpos[f"{name}_free"] = [float(v) for v in p0] + [float(v) for v in q0]
    parts.constants[name] = vessel_constants(name, entry, POT_MASS, "saucepan", "a22_pot")
    parts.constants[name]["refs"] = ["grasp catalog saucepan_2qt (hestan_2qt)"]
    return parts
