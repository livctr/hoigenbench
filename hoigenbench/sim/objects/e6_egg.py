"""crack_egg's objects (2026-11-21; ADL-048 "Crack an egg into a bowl"). New file; scene.py
discovers it. No shared file is edited: the M1 law is _a5_breakaway's BreakawayHook / breakaway_law used as is, the
lid / split loggers a4_props.HingeHook, the bowl e6_cereal's e6_bowl.

`e6_egg_carton`  the 12-egg carton (catalog egg_carton 300 x 104 x 70 mm, 0.72 kg with the eggs) as a tray (free body,
  logged `carton`) with a LID on a fold hinge along its back top edge (a passive revolute with friction: no new
  physics; HingeHook -> extra/carton_lid_q, rad, 0 = closed, + = front edge up and back), a 20 mm front tab standing
  12 mm proud of the front wall (the catalog's "pinch the lid's front tab and lift"), 11 eggs as rigid ellipsoids of
  the tray and, in the front-right cell (carton frame [+0.125, -0.026], the task's pending_objects note), the
  CRACKABLE EGG below, standing on its end in a cradle ring (the pulp cell's cup).
`e6_egg_bowl`    e6_bowl (the catalog bowl with particle-meeting bits, called unchanged) plus the catalog `dims` that
  crack_egg's rubric reads (grasp_object's dims of the same entry).

The CRACKABLE EGG (catalog egg_large 57 x 43 mm, 57 g; logged objects egg_a, egg_b, egg_f1; contents log particles).
Frame (egg_a's body): the egg's centre, x along the long axis, the split plane x = 0. In the carton x points up.
  * Shell: two hollow halves of tiles (1.5 mm boxes tangent along the meridian chords of the 57 x 43 ellipsoid: 6
    meridian segments a half, 8 / 12 / 24 tiles around; a modelled wall >= 1 mm passes the light-
    part check), A = x < 0 (logged egg_a, the free root), B = x > 0 (egg_b). Their frames coincide at the egg's centre
    until the split, as the rubric expects.
  * B on the MEMBRANE HINGE: a revolute on A at the top of the equator (egg frame (0, 0, +b)), axis -y, + = the halves'
    bottom edges part; range 0-170 deg; frictionloss MEMB_FL (the inner shell membrane holding a cracked egg shut).
    The breakaway rule (_a5_breakaway.py): pill and egg halves stay hinged.
  * The CRACK: fragment egg_f1, the three bottom tiles of A's equator segment (x from -7.4 to -0.6 mm, the patch a rim
    tap meets), on its own hinge along A's segment line (x = -7.38 mm, outer face; axis -y, + = pushed INWARD; range
    0-0.35 rad), carrying _a5_breakaway's M1 law (the joint's own load; contact-driven; irreversible): elastic to
    TAU_PEAK over X_PEAK, then the crack runs (yield falls to 0 over SOFTEN) and the dented piece stays where pushed
    (frictionloss FRAG_FL, the membrane). TAU_PEAK = F_CRACK x L_REF - FRAG_FL: F_CRACK is the shell's breaking force
    under a CONCENTRATED load at L_REF = 4.9 mm from that line (x = -2.5 mm, a tap 2.5 mm off the equator).
  * The LOCK (why an intact egg cannot be pulled apart): the fragment carries an internal arm (inside the shell, 1.4 mm
    over the inner face) ending in a tooth at x = +5.4..6.2 mm that hangs in front of a lug on B's inner bottom face
    (x = +3.7..4.9 mm; 1.55 mm engagement, 0.5 mm play; was 0.6 mm, which an impact defeated). Parting the intact halves pushes the lug into the tooth: the
    tooth's contact sits 1.8 mm inward of the fragment's hinge line, so that load turns the fragment OUTWARD, into its
    closed-pose limit, and never toward the crack (any pull force). Only an inward push on the fragment's outer face
    beyond TAU_PEAK (the rim tap; or a fingertip pressing >= ~F_CRACK there, which cracks a real egg too) turns it
    inward; >= ~0.15 rad (0.73 mm at the tap point) lifts the tooth 1.65 mm, clear of the lug, and the halves part.
    Fragment, arm, tooth are one body (egg_f1); A-fragment and A-B contacts are parent-child (MuJoCo excludes them);
    fragment-B contacts (siblings) are the lock.
  * CONTENTS (log particles, egg_w_pNN then egg_yolk): the white as WHITE_N frictionless spheres r WHITE_R (particles.py's
    water model: condim 1, priority 2, contype 2 / conaffinity 3), each weighing its share of the white; the YOLK one
    sphere r YOLK_R (the task brief allows a larger particle), condim 1. Settled once in the upright egg (standalone,
    cached in data/ by every input).

Numbers ([V] read on the source, [V-cit] a value the read source cites, [D] derived, [E] estimate, [C] chosen):
  egg 57 g, 57 x 43 mm: catalog egg_large [E there]. Shell 10 % of the egg = 5.7 g [E; Koprivica 2021: 12.8 %]; white
    33 g, yolk 17.5 g [E: USDA large-egg white / yolk ~33 / ~17 g]. Lumped contents [C]: 60 white spheres r 3 mm (0.55 g
    each) and a yolk sphere r 12 mm (a real yolk is ~30 mm across: 24 mm leaves room for a layer of white spheres in
    the 40 mm cavity).
  F_CRACK 20 N [V / V-cit band]: hen eggshell breaking force under a concentrated load (2 mm puncture probe) 26.34 N
    (Koprivica et al. 2021, J. Processing and Energy in Agriculture 25(3):82-85, doi 10.5937/jpea25-32280) [V];
    15.70 N (Voisey et al. 1978), 17.06 N (Voisey 1979), 14.63 N (Hunt 1977), 20.6-30.2 N (Krawczyk 2009) [V-cit, the
    same paper]; plate compression is higher, 32-46 N (same paper, V-cit) and 43-57 N (4.39-5.82 kgf; Benavides-Reyes
    et al. 2021, Poultry Science 100(9):101287) [V]. A bowl rim is a concentrated load: 20 N, inside the puncture band
    [C].
  X_PEAK 0.04 rad (0.2 mm at L_REF: the shell's elastic give before the crack), SOFTEN 0.02 rad [C]; armature
    armature_for(k_e) [C, numerical: X 19:14]. FRAG_FL 0.004 N m (0.8 N at L_REF holds the dented piece against the
    contents' weight on the arm, ~0.0013 N m) [E]. MEMB_FL 0.004 N m (holds a cracked egg shut against B's own and
    its contents' weight, ~0.0022 N m; ~0.1-0.2 N at a thumb) [E].
  carton: tray 30 g + 11 eggs x 57 g, lid 25 g [E; catalog total 0.72 kg]; lid fold-hinge frictionloss 0.02 N m (holds
    the 25 g lid at any angle: its weight torque <= 0.013 N m) [E]; range 0-150 deg [C].
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from . import particles as P
from ._a5_breakaway import BreakawayHook, armature_for, breakaway_law
from ._geom import f, fv
from .a4_props import HingeHook
from .a20_kibble import _particle_xml
from .base import BuildContext, ObjectParts, register

EGG = dict(a=0.0285, b=0.0215, t=0.0015, m_shell=0.0057, m_frag=0.0003, F_crack=20.0, L_ref=0.0049, x_peak=0.04,
           soften=0.02, frag_fl=0.004, memb_fl=0.004, frag_range=0.35, split_range_deg=170.0, omega_max=300.0,
           white_n=60, white_r=0.003, m_white=0.033, yolk_r=0.012, m_yolk=0.0175, friction=0.6)
REFS = ["Koprivica et al. 2021 doi 10.5937/jpea25-32280 (puncture 26.34 N; cites Voisey 1978 15.70 N, Hunt 1977 "
        "14.63 N, Krawczyk 2009 20.6-30.2 N)", "Benavides-Reyes et al. 2021 Poult Sci 100:101287 (4.39-5.82 kgf)",
        "catalog egg_large / egg_carton"]
SHELL = ('condim="4" friction="{mu} 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
         'conaffinity="19"')                                     # props + bit 2 (meets the contents particles)
CART = ('condim="4" friction="0.8 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
        'conaffinity="17"')
SEG_N = (8, 12, 12, 24, 24, 24)                                  # tiles around, meridian segments tip -> equator
FRAG_K = (-1, 0, 1)                                              # bottom tiles (around index offset) of A's segment 5
X_FRAG_END, X_B_START = -0.0006, 0.0001
UPRIGHT = np.array([math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0])  # egg x -> world +z (y about -90 deg)


def _mat2quat(Rm) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(Rm, float).reshape(9))
    return q


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qrot(q, v):
    import mujoco
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
    return out


def _box(name, pos, quat, half, attrs, mass=None, rgba="0.95 0.92 0.85 1") -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return (f'<geom name="{name}" type="box" pos="{fv(pos)}" quat="{fv(quat)}" size="{fv(half)}" rgba="{rgba}" '
            f'{attrs}{m}/>')


def tiles(e: dict = EGG) -> list[dict]:
    """Every shell tile: dict(half 'A' | 'B' | 'F', seg, k, pos, quat, half sizes) in the egg frame."""
    a, b, t = e["a"], e["b"], e["t"]
    out = []
    for s, half in ((-1.0, "A"), (1.0, "B")):
        for i, N in enumerate(SEG_N):
            t0, t1 = math.radians(15.0 * i), math.radians(15.0 * (i + 1))
            p0, p1 = np.array([a * math.cos(t0), b * math.sin(t0)]), np.array([a * math.cos(t1), b * math.sin(t1)])
            c = p1 - p0
            L = float(np.linalg.norm(c))
            n = np.array([c[1], -c[0]]) / L                          # outward meridian normal (x, r)
            rmax = max(p0[1], p1[1])
            for k in range(N):
                phi = -0.5 * math.pi + 2 * math.pi * k / N
                kk = k if k <= N // 2 else k - N                     # around index offset from the bottom tile
                who = "F" if (half == "A" and i == 5 and kk in FRAG_K) else half
                lo_ext, hi_ext = 0.0005, 0.0005                      # overlap along the meridian (tip side, equator side)
                if i == 5 and who in ("F", "B"):
                    hi_ext = 0.0                                     # no overlap across the split for siblings
                mid = 0.5 * (p0 + p1)
                e1 = np.array([s * c[0] / L, c[1] / L * math.cos(phi), c[1] / L * math.sin(phi)])
                e3 = np.array([s * n[0], n[1] * math.cos(phi), n[1] * math.sin(phi)])
                e2 = np.cross(e3, e1)
                ctr = np.array([s * mid[0], mid[1] * math.cos(phi), mid[1] * math.sin(phi)]) - e3 * (t / 2)
                hl = L / 2 + (lo_ext + hi_ext) / 2
                ctr = ctr + e1 * (hi_ext - lo_ext) / 2
                if i == 5 and who in ("F", "B"):                     # pull the equator end back from x = 0
                    x_end = X_FRAG_END if who == "F" else X_B_START
                    shorten = ((ctr + hl * e1)[0] - x_end) / e1[0]
                    hl -= shorten / 2
                    ctr = ctr - e1 * shorten / 2
                w = rmax * math.tan(math.pi / N) * 1.04
                out.append({"half": who, "seg": i, "k": kk, "pos": ctr, "quat": _mat2quat(np.column_stack([e1, e2, e3])),
                            "half_size": np.array([hl, w, t / 2])})
    return out


def lock_parts(e: dict = EGG) -> dict:
    """Arm + tooth (fragment) and lug (B), boxes in the egg frame (see the module docstring)."""
    # the tooth / lug overlap along the egg's radius was 0.6 mm; an impact (a 0.5 m/s tap) pressed the lug
    # > 0.6 mm into the tooth, the box-box contact then resolved along z and the lug slid under the tooth (an intact
    # egg opened 47 deg). Now arm 0.6 mm higher, tooth 2.35 mm tall, lug 2.3 mm tall: 1.55 mm overlap (releases at a
    # fragment turn >= ~0.13 rad = 0.65 mm inward at the tap point); play 0.5 mm (the tooth swings ~0.4 mm toward the
    # lug while it lifts: no jam); clearances >= 0.14 mm (lug top - arm, tooth - B's tile).
    return {"riser": ((-0.0030, 0.0, -0.0185), (0.0005, 0.0012, 0.0014)),
            "arm": ((0.00135, 0.0, -0.0171), (0.00485, 0.0012, 0.0003)),
            "tooth": ((0.0058, 0.0, -0.017975), (0.0004, 0.0012, 0.001175)),
            "lug": ((0.0043, 0.0, -0.01875), (0.0006, 0.0018, 0.00115))}


FRAG_HINGE = np.array([-0.0285 * math.cos(math.radians(75.0)), 0.0, -0.0215 * math.sin(math.radians(75.0))])
SPLIT_HINGE = np.array([0.0, 0.0, 0.0215])


def egg_law(e: dict = EGG):
    tau = e["F_crack"] * e["L_ref"] - e["frag_fl"]
    return breakaway_law("egg_f1_hinge", "crack", tau, x_peak=e["x_peak"], soften=e["soften"], residual=0.0,
                         refs=REFS[:2])


def egg_xml(e: dict = EGG, name_free: str = "egg_a_free", pos=(0, 0, 0), quat=(1, 0, 0, 0)) -> tuple[str, dict]:
    sh = SHELL.format(mu=f(e["friction"]))
    T = tiles(e)
    areas = {h: sum(4 * tt["half_size"][0] * tt["half_size"][1] for tt in T if tt["half"] == h) for h in "ABF"}
    m_ab = e["m_shell"] - e["m_frag"]
    mass_of = {"A": m_ab * areas["A"] / (areas["A"] + areas["B"]), "B": m_ab * areas["B"] / (areas["A"] + areas["B"]),
               "F": e["m_frag"]}
    g = {h: [] for h in "ABF"}
    for j, tt in enumerate(T):
        h = tt["half"]
        ar = 4 * tt["half_size"][0] * tt["half_size"][1]
        lab = {"A": "egg_a", "B": "egg_b", "F": "egg_f1"}[h]
        g[h].append(_box(f"{lab}_t{tt['seg']}_{j}", tt["pos"],
                         tt["quat"], tt["half_size"], sh, mass=0.9 * mass_of[h] * ar / areas[h]))
    lp = lock_parts(e)
    q1 = (1, 0, 0, 0)
    for nm in ("riser", "arm", "tooth"):
        g["F"].append(_box(f"egg_f1_{nm}", lp[nm][0], q1, lp[nm][1], sh, mass=0.1 * mass_of["F"] / 3, rgba="0.9 0.85 0.7 1"))
    g["B"].append(_box("egg_b_lug", lp["lug"][0], q1, lp["lug"][1], sh, mass=0.1 * mass_of["B"], rgba="0.9 0.85 0.7 1"))
    g["A"].append(f'<geom name="egg_a_ballast" type="sphere" size="0.002" pos="-0.012 0 0" contype="0" conaffinity="0" '
                  f'group="3" mass="{f(0.1 * mass_of["A"])}"/>')
    law = egg_law(e)
    arm = armature_for(law.k_e, omega_max=e["omega_max"])
    lo, hi = 0.0, e["frag_range"]
    fj = (f'<joint name="egg_f1_hinge" type="hinge" axis="0 -1 0" pos="{fv(FRAG_HINGE)}" range="{f(lo)} {f(hi)}" '
          f'limited="true" stiffness="{f(law.k_e)}" springref="0" armature="{f(arm)}" damping="0" '
          f'frictionloss="{f(e["frag_fl"])}" solreflimit="0.004 1" solimplimit="0.95 0.99 0.001"/>')
    sr = math.radians(e["split_range_deg"])
    bj = (f'<joint name="egg_b_hinge" type="hinge" axis="0 -1 0" pos="{fv(SPLIT_HINGE)}" range="0 {f(sr)}" '
          f'limited="true" frictionloss="{f(e["memb_fl"])}" damping="0.0002" armature="1e-6" solreflimit="0.004 1" '
          f'solimplimit="0.95 0.99 0.001"/>')
    xml = (f'<body name="egg_a" pos="{fv(pos)}" quat="{fv(quat)}"><freejoint name="{name_free}"/>' + "".join(g["A"]) +
           f'<body name="egg_b" pos="0 0 0">{bj}' + "".join(g["B"]) + '</body>' +
           f'<body name="egg_f1" pos="0 0 0">{fj}' + "".join(g["F"]) + '</body></body>')
    info = {"masses": mass_of, "law": law.as_constants(), "armature": arm, "n_tiles": {h: len(g[h]) for h in "ABF"}}
    return xml, info


def _contents_cp(e: dict) -> dict:
    cp = dict(P.PARTICLE_DEFAULTS)
    cp.update(radius=e["white_r"], friction=0.0, friction_spin=0.0, friction_roll=0.0, condim=1,
              rgba=(0.95, 0.95, 0.8, 0.9))
    return cp


def _contents_xml(names, pos, e: dict) -> str:
    cp = _contents_cp(e)
    white = _particle_xml(names[:-1], pos[:-1], e["m_white"] / (len(names) - 1), cp)
    yc = dict(cp, radius=e["yolk_r"], rgba=(1.0, 0.7, 0.1, 1.0))
    return white + "\n" + _particle_xml(names[-1:], pos[-1:], e["m_yolk"], yc)


def settle_contents(e: dict = EGG) -> dict:
    """Contents settled in the upright egg (egg frame positions), cached under data/ by every input."""
    key = {"v": 2, "egg": {k: v for k, v in e.items()}, "seg": SEG_N, "frag": FRAG_K}
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:12]
    path = P.DATA_DIR / f"e6_egg_{h}.npz"
    if path.exists():
        with np.load(path) as z:
            return {"pos": z["pos"].copy(), "info": json.loads(str(z["info"]))}
    import mujoco
    a, b, t = e["a"], e["b"], e["t"]
    ri, ai = b - t - e["white_r"] - 0.0005, a - t - e["white_r"] - 0.0005
    yolk = np.array([-(ai - e["yolk_r"] + e["white_r"]) + 0.002, 0.0, 0.0])   # yolk low in the upright egg (x down = -)
    st = 2 * e["white_r"] + 0.0002
    best = []
    for off in np.linspace(0.0, st, 4, endpoint=False):
        cand = []
        for x in np.arange(-ai + off, ai + 1e-9, st):
            for y in np.arange(-ri, ri + 1e-9, st):
                for z in np.arange(-ri, ri + 1e-9, st):
                    p = np.array([x, y, z])
                    near_lock = -0.0045 <= x <= 0.0070 and abs(y) <= 0.0030 and z <= -0.0155
                    if (x / ai) ** 2 + (y / ri) ** 2 + (z / ri) ** 2 <= 1.0 and not near_lock and \
                            np.linalg.norm(p - yolk) >= e["yolk_r"] + e["white_r"] + 0.0003:
                        cand.append(p)
        best = cand if len(cand) > len(best) else best
    cand = best
    cand = np.array(sorted(cand, key=lambda p: p[0]))
    n = int(e["white_n"])
    if len(cand) < n:
        raise ValueError(f"e6_egg: only {len(cand)} white slots for {n}")
    pos_e = np.vstack([cand[:n], yolk[None]])
    names = P.particle_names("egg_w", n) + ["egg_yolk"]
    exml, _ = egg_xml(e, pos=(0, 0, 0.2), quat=UPRIGHT)
    exml = exml.replace('<freejoint name="egg_a_free"/>', "")
    world = np.array([_qrot(UPRIGHT, p) + [0, 0, 0.2] for p in pos_e])
    xml = (f'<mujoco><option timestep="0.002" integrator="implicitfast" solver="CG" iterations="300"/>'
           f'<size memory="200M"/><worldbody>{exml}{_contents_xml(names, world, e)}</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(int(1.5 / 0.002)):
        mujoco.mj_step(m, d)
    qinv = UPRIGHT * np.array([1, -1, -1, -1])
    out = np.array([_qrot(qinv, d.xpos[m.body(nm).id] - [0, 0, 0.2]) for nm in names])
    inside = [bool((p[0] / (a - t)) ** 2 + (p[1] / (b - t)) ** 2 + (p[2] / (b - t)) ** 2 <= 1.05) for p in out]
    info = {"vmax_end": float(np.abs(d.qvel).max()), "n_inside": int(sum(inside)), "n": len(names)}
    P._atomic_save(path, pos=out, key=json.dumps(key, sort_keys=True, default=float), info=json.dumps(info))
    return {"pos": out, "info": info}


def carton_xml(name: str, pos, quat, e: dict = EGG) -> tuple[str, dict]:
    """Tray (free) + lid (fold hinge) + cradle ring + 11 rigid eggs; returns xml and constants."""
    W, D, Hb, wt = 0.150, 0.052, 0.040, 0.002          # half length, half depth, tray wall height, wall thickness
    Ht = 0.070
    tray = []
    q1 = (1, 0, 0, 0)
    tray.append(_box(f"{name}_floor", (0, 0, wt / 2), q1, (W, D, wt / 2), CART, rgba="0.75 0.7 0.6 1"))
    for sx in (-1, 1):
        tray.append(_box(f"{name}_wx{sx:+d}", (sx * (W - wt / 2), 0, Hb / 2), q1, (wt / 2, D, Hb / 2), CART,
                         rgba="0.75 0.7 0.6 1"))
    for sy in (-1, 1):
        tray.append(_box(f"{name}_wy{sy:+d}", (0, sy * (D - wt / 2), Hb / 2), q1, (W, wt / 2, Hb / 2), CART,
                         rgba="0.75 0.7 0.6 1"))
    # cradle ring under every cell: 8 boxes, inner radius 16 mm, top at z = 14 mm
    cells = [(-0.125 + 0.05 * i, sy * 0.026) for i in range(6) for sy in (-1, 1)]
    r_in, z_ring = 0.016, 0.014
    egg_c = z_ring - (e["a"] - e["a"] * math.sqrt(1 - (r_in / e["b"]) ** 2)) + e["a"]   # egg centre height
    for ci, (cx, cy) in enumerate(cells):
        for k in range(8):
            ph = 2 * math.pi * k / 8
            rc = r_in + 0.004
            tray.append(f'<geom name="{name}_cr{ci}_{k}" type="box" pos="{f(cx + rc * math.cos(ph))} '
                        f'{f(cy + rc * math.sin(ph))} {f(z_ring / 2)}" euler="0 0 {f(ph)}" size="0.004 0.0075 '
                        f'{f(z_ring / 2)}" rgba="0.75 0.7 0.6 1" {CART}/>')
    free_cell = (0.125, -0.026)
    for ci, (cx, cy) in enumerate(cells):
        if abs(cx - free_cell[0]) < 1e-6 and abs(cy - free_cell[1]) < 1e-6:
            continue
        tray.append(f'<geom name="{name}_egg{ci}" type="ellipsoid" size="{f(e["b"])} {f(e["b"])} {f(e["a"])}" '
                    f'pos="{f(cx)} {f(cy)} {f(egg_c)}" rgba="0.95 0.92 0.85 1" {CART} mass="0.057"/>')
    # masses: the tray parts share 30 g
    n_geo = sum(1 for s in tray if "_egg" not in s)
    tray = [s.replace("/>", f' mass="{f(0.030 / n_geo)}"/>') if "_egg" not in s else s for s in tray]
    # lid (closed pose, tray frame), hinge at the back top edge, axis -x (+ = front edge up and back)
    lt = 0.002
    lid = [_box(f"{name}_lid_top", (0, 0, Ht - lt / 2), q1, (W, D, lt / 2), CART, rgba="0.8 0.75 0.65 1"),
           _box(f"{name}_lid_front", (0, -D + lt / 2, (Hb + Ht) / 2), q1, (W, lt / 2, (Ht - Hb) / 2), CART,
                rgba="0.8 0.75 0.65 1"),
           _box(f"{name}_lid_tab", (0.0, -D - 0.006, Hb + 0.002), q1, (0.010, 0.006, 0.002), CART,
                rgba="0.7 0.6 0.5 1")]
    for sx in (-1, 1):
        lid.append(_box(f"{name}_lid_x{sx:+d}", (sx * (W - lt / 2), 0, (Hb + Ht) / 2), q1, (lt / 2, D, (Ht - Hb) / 2),
                        CART, rgba="0.8 0.75 0.65 1"))
    lid = [s.replace("/>", f' mass="{f(0.025 / len(lid))}"/>') for s in lid]
    hinge = (0.0, D, Hb)
    lid_rel = [s for s in lid]
    jl = (f'<joint name="{name}_lid_hinge" type="hinge" axis="-1 0 0" pos="{fv(hinge)}" range="0 {f(math.radians(150))}" '
          f'limited="true" frictionloss="0.02" damping="0.002" armature="1e-5"/>')
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}"><freejoint name="{name}_free"/>' + "".join(tray) +
           f'<body name="{name}_lid" pos="0 0 0">{jl}' + "".join(lid_rel) + '</body></body>')
    const = {"entity": name, "kind": "carton", "builder": "e6_egg_carton", "catalog": "egg_carton",
             "mass": 0.030 + 0.025 + 11 * 0.057, "dims": {"length": 2 * W, "depth": 2 * D, "height": Ht},
             "lid_joint": f"{name}_lid_hinge", "lid_hinge_local": list(hinge), "lid_axis_local": [-1, 0, 0],
             "lid_tab_local": [0.0, -D - 0.006, Hb + 0.002], "lid_range": [0.0, math.radians(150)], "closed_q": 0.0,
             "egg_cell_local": [free_cell[0], free_cell[1], egg_c], "parts": [f"{name}_lid"]}
    return xml, const


@register("e6_egg_carton")
def build_egg_carton(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    e = dict(EGG)
    e.update({k: type(EGG[k])(v) for k, v in (params.get("egg") or {}).items()})
    p0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat)
    cxml, cc = carton_xml(name, p0, q0, e)
    egg_p = p0 + _qrot(q0, cc["egg_cell_local"])
    egg_q = _qmul(q0, UPRIGHT)
    exml, info = egg_xml(e, pos=egg_p, quat=egg_q)
    res = settle_contents(e)
    names = P.particle_names("egg_w", int(e["white_n"])) + ["egg_yolk"]
    world = np.array([egg_p + _qrot(egg_q, p) for p in res["pos"]])
    parts = ObjectParts(name=name)
    parts.worldbody = cxml + "\n" + exml + "\n" + _contents_xml(names, world, e)
    parts.entities.update({name: [name], f"{name}_lid": [f"{name}_lid"], "egg_a": ["egg_a"], "egg_b": ["egg_b"],
                           "egg_f1": ["egg_f1"], "egg_contents": names})
    parts.object_frames.update({name: name, "egg_a": "egg_a", "egg_b": "egg_b", "egg_f1": "egg_f1"})
    parts.particles = names
    parts.unlogged_self_contacts = names
    parts.init_qpos[f"{name}_free"] = [*map(float, p0), *map(float, q0)]
    parts.init_qpos["egg_a_free"] = [*map(float, egg_p), *map(float, egg_q)]
    parts.init_qpos.update({nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for nm, x in zip(names, world)})
    law = egg_law(e)
    parts.hooks += [HingeHook("carton_lid", f"{name}_lid_hinge"), HingeHook("egg_split", "egg_b_hinge"),
                    BreakawayHook("egg", [law])]
    parts.constants[name] = cc
    common = {"builder": "e6_egg_carton", "catalog": "egg_large", "up_axis": [1, 0, 0]}
    parts.constants["egg_a"] = {**common, "entity": "egg_a", "kind": "egg_half", "mass": 0.057,
                                "parts": ["egg_b", "egg_f1"], "egg": {k: v for k, v in e.items()},
                                "split_joint": "egg_b_hinge", "split_hinge_local": SPLIT_HINGE.tolist(),
                                "crack_joint": "egg_f1_hinge", "crack_hinge_local": FRAG_HINGE.tolist(),
                                "crack_law": law.as_constants(), "lock": {k: [list(v[0]), list(v[1])] for k, v in
                                                                          lock_parts(e).items()},
                                "info": info, "refs": REFS}
    parts.constants["egg_b"] = {**common, "entity": "egg_b", "kind": "egg_half", "parent": "egg_a",
                                "mass": info["masses"]["B"]}
    parts.constants["egg_f1"] = {**common, "entity": "egg_f1", "kind": "egg_fragment", "parent": "egg_a",
                                 "mass": info["masses"]["F"]}
    parts.constants["_top"] = {"planned_particles": {"egg_contents": {"N": len(names), "white": int(e["white_n"]),
                                                                      "yolk": 1, "settle": res["info"]}}}
    return parts


@register("e6_egg_bowl")
def build_egg_bowl(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    from .e6_cereal import build_bowl
    from .a22_rice import catalog_entry
    from hoigenbench.grasp.api import dims
    parts = build_bowl(name, params, ctx)
    parts.constants[name]["dims"] = {k: v for k, v in dims(catalog_entry("bowl")).items() if k not in ("lo", "hi")}
    parts.constants[name]["builder"] = "e6_egg_bowl"
    return parts
