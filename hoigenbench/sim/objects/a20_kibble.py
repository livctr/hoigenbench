"""`a20_kibble_bin`: a lidded kibble storage bin holding a settled pile of dry dog food and a scoop resting on the pile
(ADL-026 "Fill the dog's food bowl"). New file; scene.py discovers it.

    - name: bin
      type: a20_kibble_bin
      on_table: [-0.10, 0.17]       # the middle of the bin's FRONT face on the table top (lidded_box's frame)
      yaw_deg: 0
      params: {width: 0.22, depth: 0.17, height: 0.16, count: 450}

What it builds (one builder, so a start that moves the bin moves its contents with it):
  * the BIN: the `lidded_box` builder CALLED UNCHANGED (static open box, lid on a hinge along the top back edge with
    the lid-holds-position frictionloss, LidHook -> extra `<name>_q`). Entities `<name>` (lid) and `<name>_box`.
  * the KIBBLE: `count` rigid spheres on free joints (`kibble_pNNN`, entity "kibble", logged in log["particles"] in this
    order), frictional (condim 3), priority 2 so their contact parameters govern every contact they make (walls, scoop,
    bowl, hands), bitmask contype 2 / conaffinity 3 like particles.py's water (they meet every contype-1 geom: furniture,
    the bin's walls, the body; the bowl's thin shells; each other).
  * the SCOOP: a free rigid open-front scoop (`<scoop>`, entity and object frame `<scoop>`): floor, back wall, two side
    walls (boxes, 3 mm) and a capsule handle out of the back wall. Bitmask contype 16 / conaffinity 19 (remote.py's
    prop bits 16 / 17 plus bit 2: the kibble). Frame: origin at the middle of the floor's underside, +y = from the
    handle to the open front (the digging edge), z up out of the floor.
  * scoop_kind "cup" (2026-11-15; dog_food_bowl): the scoop is instead the grasp catalog's
    measuring_cup_1cup built by a22_rice.vessel_body_xml (catalog parts, 0.091 kg, the same prop contact bits),
    dropped upright on the pile at scoop_xy with its handle (+x) at scoop_yaw_deg; constants: a22_rice's
    vessel_constants (interior_profile, rim_z, handle pos / size) + interior (the bounding box), handle a / b / r (the
    flat handle's centre line, half width), level_count = level_count_geometric (V / v_p). The open scoop's settle key
    and cache are unchanged.
  The pile and the scoop's pose are a SETTLED configuration computed once by a standalone simulation (the bin's floor
  and walls + the kibble, then the scoop dropped onto the pile and settled with it) under the scene's solver options
  (implicitfast, CG, elliptic cone, impratio 10, noslip 10, dt 2 ms) and cached in data/ (key = every input). Nothing
  acts on any of it: no hook beyond the lid's angle report.

Numbers ([V] read on the source, [D] derived, [E] estimate, [C] chosen, [U] unverified):
  bin 0.22 x 0.17 x 0.16 m outer, 6 mm walls [E: small pet-food storage bins hold 5-8 L, e.g. 7 qt boxes ~0.27 x 0.19 x
    0.17 m in listings, U; scaled so the opening and the lid stay within seated reach]; lid as lidded_box (PP, 905 kg/m3).
  kibble radius 8 mm (16 mm pieces) [E: large-breed kibble is commonly 14-20 mm across (product listings, U); spheres
    stand in for the disc / kidney shapes]; piece density 630 kg/m3 [D: bulk density of dry extruded dog food
    0.35-0.42 g/mL (extrusion literature, e.g. Riaz 2009 / pet-food bulk-density specs, U) / random packing 0.60]
    -> 1.35 g a piece [D]; friction 0.5 [E: angle of repose of dry kibble ~30-35 deg, tan = 0.58-0.70, U; on PP / steel
    lower]; condim 3 (rolling friction, condim 6, made the pile too stiff to plunge a scoop into and cost 2x: bench);
    solref 0.010 1 [C: kibble_bench.json - with particles.py's 0.004 a scoop pushed by a stiff hand threw 20-40 pieces
    out of the bin; at 0.010 with a compliant hand none], solimp 0.95 0.99 0.001 (particles.py's).
  count 450 [C: a ~1.6 L pile ~5 cm deep in this bin; cost 450 frictional spheres measured in feasibility.md].
  scoop: floor 80 x 100 mm, side walls 35 mm, back wall 45 mm, 3 mm walls, handle capsule r 11 mm x 100 mm rising 11 deg
    [E: 1-cup pet-food scoops are ~8-9 cm wide, 10-12 cm long, with a 10-12 cm handle (listings, U)]; level volume
    ~0.26 L [D: 74 x 97 x 35 mm inside]; mass 0.06 kg [E: plastic 1-cup scoops 30-60 g, listings, U].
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

KIBBLE: dict[str, Any] = {
    "radius": 0.008, "friction": 0.5, "friction_spin": 0.005, "friction_roll": 0.0001, "condim": 3,
    "solref": (0.010, 1.0), "solimp": (0.95, 0.99, 0.001),
    "margin": 0.0, "rgba": (0.55, 0.36, 0.18, 1.0), "density": 630.0,
}
SCOOP: dict[str, Any] = {
    "floor": (0.075, 0.090), "t": 0.003, "side_h": 0.035, "back_h": 0.045,
    "handle_r": 0.011, "handle_len": 0.075, "handle_rise_deg": 11.0, "mass": 0.06,
    "rgba": (0.85, 0.20, 0.20, 1.0),
}
DEFAULTS: dict[str, Any] = {
    "width": 0.212, "depth": 0.162, "height": 0.16, "wall": 0.006,
    "count": 560, "seed": 0, "entity": "kibble",
    "scoop_name": "scoop", "scoop_xy": [-0.045, 0.081], "scoop_yaw_deg": 90.0,   # bin frame; yaw of the scoop's +y
    "kibble": {}, "scoop": {},
    # "open": the open-front scoop (SCOOP above); "cup": a closed 1-cup measuring-cup scoop from the grasp catalog
    # (CUP_CATALOG; 2026-11-15), resting upright on the pile, scoop_yaw_deg = the yaw of its handle (+x)
    "scoop_kind": "open",
    # opt-in, cup scoop only (2026-11-26): scoop_handle {kind: bar, r, length, rise_deg} = a22_rice's
    # bar_handle_entry (the same cup bowl with a round 22 mm handle, as the open scoop's); None = the flat handle
    "scoop_handle": None,
    # opt-in (2026-12-04): lid_start_deg = the lid starts open at this hinge angle (held by its
    # frictionloss); scoop_tilt_deg = the cup scoop is dropped tilted about its y axis by this angle (handle +x up), and
    # the drop settles against walls of the bin's REAL height (so a handle can come to rest across the rim). None = as before.
    "lid_start_deg": None, "scoop_tilt_deg": None,
}
CUP_CATALOG = "measuring_cup_1cup"   # 1-cup stainless measuring cup with a flat handle (catalog sizes and mass, 0.091 kg)
SCOOP_BITS = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
              'contype="16" conaffinity="19" group="0"')
SETTLE_OPTION = ('timestep="0.002" integrator="implicitfast" solver="CG" iterations="100" ls_iterations="50" '
                 'tolerance="1e-8" cone="elliptic" impratio="10" noslip_iterations="10"')
REFS = ["lidded_box called unchanged for the bin", "kibble size: large-breed kibble 14-20 mm (listings, U)",
        "dry dog food bulk density 0.35-0.42 g/mL (U)", "1-cup pet-food scoops (listings, U)"]


def scoop_geometry(sp: dict) -> dict:
    """Scoop parts in the scoop frame (origin: floor underside middle; +y open front; z up)."""
    fw, fl = (float(v) for v in sp["floor"])
    t, hs, hb = float(sp["t"]), float(sp["side_h"]), float(sp["back_h"])
    hr, hl, rise = float(sp["handle_r"]), float(sp["handle_len"]), math.radians(float(sp["handle_rise_deg"]))
    boxes = {
        "floor": ((0.0, 0.0, t / 2), (fw / 2, fl / 2, t / 2)),
        "back": ((0.0, -fl / 2 + t / 2, hb / 2), (fw / 2, t / 2, hb / 2)),
        "side_l": ((-fw / 2 + t / 2, 0.0, hs / 2), (t / 2, fl / 2, hs / 2)),
        "side_r": ((fw / 2 - t / 2, 0.0, hs / 2), (t / 2, fl / 2, hs / 2)),
    }
    a = np.array([0.0, -fl / 2 - hr * 0.5, hb * 0.65])
    b = a + hl * np.array([0.0, -math.cos(rise), math.sin(rise)])
    interior = {"lo": [-fw / 2 + t, -fl / 2 + t, t], "hi": [fw / 2 - t, fl / 2, hs]}
    vol = (fw - 2 * t) * (fl - t) * (hs - t)
    return {"boxes": boxes, "handle": (a, b, hr), "interior": interior, "level_volume": vol}


def scoop_body_xml(name: str, sp: dict, pos, quat, joint: bool = True) -> str:
    g = scoop_geometry(sp)
    m = float(sp["mass"])
    vols = {k: 8 * h[0] * h[1] * h[2] for k, (_, h) in g["boxes"].items()}
    a, b, hr = g["handle"]
    hv = math.pi * hr * hr * float(np.linalg.norm(b - a)) * 0.35       # a hollow moulded handle: ~35 % solid [E]
    tot = sum(vols.values()) + hv
    rgba = fv(sp["rgba"])
    out = [f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">']
    if joint:
        out.append(f'<freejoint name="{name}_free"/>')
    for k, (c, h) in g["boxes"].items():
        out.append(f'<geom name="{name}_{k}" type="box" pos="{fv(c)}" size="{fv(h)}" {SCOOP_BITS} rgba="{rgba}" '
                   f'mass="{f(m * vols[k] / tot)}"/>')
    out.append(f'<geom name="{name}_handle" type="capsule" fromto="{fv(a)} {fv(b)}" size="{f(hr)}" {SCOOP_BITS} '
               f'rgba="{rgba}" mass="{f(m * hv / tot)}"/>')
    out.append("</body>")
    return "".join(out)


def _bin_geoms(W, D, H, t, tall: bool = True) -> str:
    """The bin's floor and walls as world geoms (bin frame = world), tall walls for the loose start (tall=False: H)."""
    hz = max(H, 0.5) if tall else H
    g = [((0, D / 2, t / 2), (W / 2, D / 2, t / 2)), ((0, t / 2, hz / 2), (W / 2, t / 2, hz / 2)),
         ((0, D - t / 2, hz / 2), (W / 2, t / 2, hz / 2)), ((-W / 2 + t / 2, D / 2, hz / 2), (t / 2, D / 2, hz / 2)),
         ((W / 2 - t / 2, D / 2, hz / 2), (t / 2, D / 2, hz / 2))]
    return "".join(f'<geom type="box" pos="{fv(c)}" size="{fv(h)}" {BOX_CONTACT}/>' for c, h in g)


def random_in_box(n: int, r: float, lo, hi, packing: float = 0.25, rng=None) -> np.ndarray:
    """`n` non-overlapping sphere centres placed at random (loose) in the box [lo, hi] (xy), growing upward from lo[2]."""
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
        if pts:
            arr = np.asarray(pts)
            if np.min(np.sum((arr - q) ** 2, axis=1)) < d2:
                continue
        pts.append(q)
    out = np.asarray(pts)
    return out[np.argsort(out[:, 2])]


def _particle_xml(names, pos, mass, kp) -> str:
    """One free body + sphere per piece (particles.py's layout: joint and geom named like the body), with this
    builder's own contact attributes (sliding, torsional and rolling friction; priority 2; bits 2 / 3)."""
    sr, si = kp["solref"], kp["solimp"]
    ga = (f'type="sphere" size="{f(kp["radius"])}" condim="{int(kp["condim"])}" '
          f'friction="{f(kp["friction"])} {f(kp["friction_spin"])} {f(kp["friction_roll"])}" solref="{fv(sr)}" '
          f'solimp="{fv(si)}" priority="2" margin="{f(kp["margin"])}" rgba="{fv(kp["rgba"])}" contype="2" '
          f'conaffinity="3" group="1"')
    return "\n".join(f'<body name="{nm}" pos="{fv(x)}"><freejoint name="{nm}"/><geom name="{nm}" {ga} '
                     f'mass="{f(mass)}"/></body>' for nm, x in zip(names, pos))


def settle_bin(W, D, H, t, n, kp, mass, sp, scoop_xy, scoop_yaw, seed, seconds=(2.5, 2.0), body_fn=None, tilt=None) -> dict:
    """Standalone settle in the bin frame: kibble alone, then the scoop dropped on the pile and settled with it.
    body_fn(name, pos, quat) -> the scoop's body XML (default: the open-front scoop of `sp`)."""
    import mujoco
    r = float(kp["radius"])
    lo = (-W / 2 + t, t, t)
    hi = (W / 2 - t, D - t, H)
    init = random_in_box(n, r, lo, hi, rng=np.random.default_rng(seed))
    names = P.particle_names("s", n)

    def run(xml, steps, damp_tail=True):
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        for k in range(steps):
            mujoco.mj_step(m, d)
            if damp_tail and k > steps * 0.6:
                d.qvel[:] *= 0.98
        return m, d

    head = f'<mujoco><option {SETTLE_OPTION}/><size memory="512M"/><worldbody>{_bin_geoms(W, D, H, t)}'
    m1, d1 = run(head + _particle_xml(names, init, mass, kp) + "</worldbody></mujoco>", int(seconds[0] / 0.002))
    pos1 = d1.qpos.reshape(-1, 7)[:, :3].copy()
    # drop the scoop just above the pile under its footprint
    sx, sy = (float(v) for v in scoop_xy)
    near = np.hypot(pos1[:, 0] - sx, pos1[:, 1] - sy) < 0.08
    z0 = float(pos1[near, 2].max() if near.any() else pos1[:, 2].max()) + r + 0.004
    sq = quat_z(math.radians(scoop_yaw))
    head2 = head
    if tilt is not None:                      # opt-in: tilted drop (handle +x up), real-height walls
        a_ = math.radians(float(tilt))
        sq = quat_mul(sq, np.array([math.cos(-a_ / 2), 0.0, math.sin(-a_ / 2), 0.0]))
        z0 += 0.045 * math.sin(a_)
        head2 = head.replace(_bin_geoms(W, D, H, t), _bin_geoms(W, D, H, t, tall=False))
    body = (body_fn or (lambda nm, p_, q_: scoop_body_xml(nm, sp, p_, q_)))("scoop", (sx, sy, z0), sq)
    xml2 = (head2 + _particle_xml(names, pos1, mass, kp) + body
            + "</worldbody></mujoco>")
    m2, d2 = run(xml2, int(seconds[1] / 0.002))
    q = d2.qpos.reshape(-1)
    pos2 = q[:7 * n].reshape(-1, 7)[:, :3].copy()
    sc = q[7 * n:7 * n + 7].copy()
    vmax = float(np.abs(d2.qvel).max())
    return {"pos": pos2, "scoop": sc, "info": {"vmax_end": vmax, "ncon": int(d2.ncon), "z_drop": z0}}


def _cached_settle(key: dict, fn) -> dict:
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:12]
    path = P.DATA_DIR / f"a20_kibble_{h}.npz"
    if path.exists():
        with np.load(path) as z:
            return {"pos": z["pos"].copy(), "scoop": z["scoop"].copy(), "info": json.loads(str(z["info"]))}
    res = fn()
    P._atomic_save(path, pos=res["pos"], scoop=res["scoop"], key=json.dumps(key, sort_keys=True, default=float),
                   info=json.dumps(res["info"]))
    return res


@register("a20_kibble_bin")
def build_kibble_bin(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DEFAULTS, **(params or {})}
    kp = {**KIBBLE, **(d.get("kibble") or {})}
    sp = {**SCOOP, **(d.get("scoop") or {})}
    W, D, H, t = float(d["width"]), float(d["depth"]), float(d["height"]), float(d["wall"])
    bin_params = {k: v for k, v in d.items() if k not in DEFAULTS or k in ("width", "depth", "height", "wall")}
    parts = build_lidded_box(name, bin_params, ctx)
    if d.get("lid_start_deg") is not None:    # opt-in, as a22_rice's
        parts.init_qpos[f"{name}_hinge"] = [math.radians(float(d["lid_start_deg"]))]
    n, r = int(d["count"]), float(kp["radius"])
    mass = float(kp["density"]) * 4.0 / 3.0 * math.pi * r ** 3
    key = {"v": 1, "W": W, "D": D, "H": H, "t": t, "n": n, "kp": {k: v for k, v in kp.items() if k != "rgba"},
           "mass": mass, "sp": {k: v for k, v in sp.items() if k != "rgba"}, "scoop_xy": list(d["scoop_xy"]),
           "scoop_yaw": float(d["scoop_yaw_deg"]), "seed": int(d["seed"]), "opt": SETTLE_OPTION}
    cup = str(d["scoop_kind"]) == "cup"
    body_fn = None
    if cup:                                   # the open scoop's key (and its cached settle) stays as it was
        from .a22_rice import CUP_INERTIA, CUP_MASS, bar_handle_entry, catalog_entry, vessel_body_xml
        entry = bar_handle_entry(catalog_entry(CUP_CATALOG), d.get("scoop_handle"))
        key = {**key, "kind": "cup", "cup": CUP_CATALOG, "cup_mass": CUP_MASS}
        if d.get("scoop_handle"):
            key["handle"] = [p for p in entry["parts"] if p["name"] == "handle"][0]
        key.pop("sp")
        body_fn = lambda nm, p_, q_: vessel_body_xml(nm, entry, CUP_MASS, CUP_INERTIA, p_, q_)   # noqa: E731
    tilt = d.get("scoop_tilt_deg")
    if tilt is not None:                      # opt-in (default key unchanged)
        key["tilt"] = float(tilt)
    res = _cached_settle(key, lambda: settle_bin(W, D, H, t, n, kp, mass, sp, d["scoop_xy"], float(d["scoop_yaw_deg"]),
                                                 int(d["seed"]), body_fn=body_fn, tilt=tilt))
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    R0 = quat_to_mat(q0)
    world = p0 + res["pos"] @ R0.T
    ent = str(d["entity"])
    names = P.particle_names(ent, n)
    sname = str(d["scoop_name"])
    s_pos = p0 + R0 @ res["scoop"][:3]
    s_quat = quat_mul(q0, res["scoop"][3:7])
    s_quat = s_quat / np.linalg.norm(s_quat)
    sxml = body_fn(sname, s_pos, s_quat) if cup else scoop_body_xml(sname, sp, s_pos, s_quat)
    parts.worldbody += "\n" + _particle_xml(names, world, mass, kp) + "\n" + sxml
    parts.entities[ent] = names
    parts.entities[sname] = [sname]
    parts.object_frames[sname] = sname
    parts.particles = names
    parts.unlogged_self_contacts = names
    parts.init_qpos.update({nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for nm, x in zip(names, world)})
    parts.init_qpos[f"{sname}_free"] = [float(v) for v in s_pos] + [float(v) for v in s_quat]
    pile_top = float(np.sort(res["pos"][:, 2])[-max(1, n // 20):].mean())
    v_p = (W - 2 * t) * (D - 2 * t) * (pile_top - t) / n     # bulk volume per piece in the bin [D]
    c = parts.constants[name]
    c.update({"kind": "kibble_bin", "builder": "a20_kibble_bin",
              "particles": {"entity": ent, "N": n, "radius": r, "mass_each": round(mass, 9), "v_p": round(v_p, 9),
                            "friction": float(kp["friction"]), "condim": int(kp["condim"])},
              "pile_top_world": float(p0[2] + pile_top), "settle": res["info"], "refs": list(c.get("refs", [])) + REFS})
    if cup:
        from .a22_rice import inner_profile, profile_volume, vessel_constants
        pts = inner_profile(entry)
        R_in, z0, rim = float(pts[-1][1]), float(pts[0][0]), float(pts[-1][0])
        hd = [p for p in entry["parts"] if p["name"] == "handle"][0]
        hp, hs = np.asarray(hd["pos"], float), np.asarray(hd["size"], float)
        V = profile_volume(pts)
        c2 = vessel_constants(sname, entry, CUP_MASS, "scoop", "a20_kibble_bin")
        bar = hd.get("kind") == "bar"
        c2.update({
            "scoop_kind": "cup",
            # the bounding box of the round interior (fakes / reports); in-scoop counts use interior_profile
            "interior": {"lo": [-R_in, -R_in, z0], "hi": [R_in, R_in, rim]},
            "level_volume": float(V), "level_count_geometric": int(round(V / v_p)),
            "level_count": int(round(V / v_p)),
            # the flat handle as a segment along its length (+x) at its mid-thickness, r = its half width
            "handle": ({**c2["handle"]} if bar else
                       {"a": [float(hp[0] - hs[0]), 0.0, float(hp[2])], "b": [float(hp[0] + hs[0]), 0.0, float(hp[2])],
                        "r": float(hs[1]), "pos": [float(v) for v in hp], "size": [float(v) for v in hs]}),
            "front_edge_local": [0.0, 0.0, rim],
        })
        parts.constants[sname] = c2
        parts.constants["_top"] = {"particles": {"entity": ent, "N": n, "radius": r, "v_p": round(v_p, 9),
                                                 "mass_each": round(mass, 9), "source": "a20_kibble_bin"}}
        return parts
    g = scoop_geometry(sp)
    a, b, hr = g["handle"]
    lo, hi = np.asarray(g["interior"]["lo"]), np.asarray(g["interior"]["hi"])
    parts.constants[sname] = {
        "entity": sname, "kind": "scoop", "builder": "a20_kibble_bin", "mass": float(sp["mass"]),
        "interior": {"lo": [float(v) for v in lo], "hi": [float(v) for v in hi]},
        "level_volume": float(g["level_volume"]), "level_count": int(round(g["level_volume"] / v_p)),
        "handle": {"a": [float(v) for v in a], "b": [float(v) for v in b], "r": float(hr)},
        "front_edge_local": [0.0, float(sp["floor"][1]) / 2, 0.0], "up_axis": [0, 0, 1],
        "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in sp.items()},
    }
    parts.constants["_top"] = {"particles": {"entity": ent, "N": n, "radius": r, "v_p": round(v_p, 9),
                                             "mass_each": round(mass, 9), "source": "a20_kibble_bin"}}
    return parts
