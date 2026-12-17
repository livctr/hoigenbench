"""Grasp primitives (hoigenbench.agents.reference.grasps): the taxonomy registry, the chord-model shapes, and the
cylindrical wraps placed by palm_frame on static cylinders (bottle body, cup, a thin rod; upright and tilted), scored
with the rubric's cyl() parts computed from the standalone contacts: palm, >= 3 long fingers, thumb, azimuth gap
<= 180 deg, knuckle line within 45 deg of the axis."""
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hoigenbench.agents.reference import grasps as G
from hoigenbench.sim.hand import HandSim, build_hand

PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
SIDE = {"R": "Right", "L": "Left"}
SOMA = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}


def _quat_z_to(a):
    a = np.asarray(a, float) / np.linalg.norm(a)
    z = np.array([0, 0, 1.0])
    v = np.cross(z, a)
    if np.linalg.norm(v) < 1e-9:
        return np.array([1.0, 0, 0, 0])
    r = Rotation.from_rotvec(v / np.linalg.norm(v) * math.acos(np.clip(z @ a, -1, 1)))
    return r.as_quat()[[3, 0, 1, 2]]


def run_wrap(gtype=1, side="L", radius=0.034, axis=(0, 0, 1), az=180.0, h=0.07, height=0.20, pads=False,
             squeeze=0.25, standoff=0.02, extra_in=0.004, free_mass=None, tsq=None, press=0.0, stop_on_palm=None, shape_kw=None, **pf):
    """Place, approach, close; return (parts dict, numbers). free_mass (kg): the object is free on a floor, then lifted
    10 cm and held 2 s (numbers: slip, mm / deg in the hand frame)."""
    S = SIDE[side]
    hp = build_hand(S, pads=pads)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    base = np.array([0.0, 0.0, 0.0 if free_mass else 0.3])
    center_geom = base + a * height / 2
    ap = G.approach(gtype, side, a, base, radius, region=(h, az), standoff=standoff, press=extra_in, **pf)
    pos, R, info = ap.pre_pos, ap.R, ap.info
    q = _quat_z_to(a)
    obj = (f'<body name="obj" pos="{center_geom[0]} {center_geom[1]} {center_geom[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">' +
           ('<freejoint/>' if free_mass else '') +
           f'<geom name="obj_g" type="cylinder" size="{radius} {height / 2}" {PROP}'
           + (f' mass="{free_mass}"' if free_mass else '') + '/></body>')
    sim = HandSim([hp], wrist_pos={S: tuple(pos)}, wrist_quat={S: tuple(Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]])},
                  extra_worldbody=obj, pads=pads, gravity=bool(free_mass), floor=bool(free_mass))
    m, d = sim.model, sim.data
    skw = dict(shape_kw or {})
    pre = G.shape(gtype, side, radius, close=0.0, **skw)
    sim.reset_pose(pre)
    sim.set_targets(pre)
    sim.step(100)
    palm_link = f"{S}Hand"
    emap = sim.hands[0].entity_map

    def link(b):
        return emap.get(b, b)

    def contacts():
        out = {}
        for b, p, fn in sim.contacts("obj"):
            if fn < 0.05:
                continue
            out.setdefault(link(b), []).append((p, fn))
        return out

    # approach along the inward normal: a static object stops the hand at the first palm contact (0.5 N; driving on
    # into it only loads the mocap weld); a free one goes to the planned palm pose (+ extra_in): stopping at the first contact
    # leaves a free object on the hypothenar edge, 6 mm off the palm centre, and the closing fingers then hold it there
    n_in = ap.direction
    steps = int(0.8 / m.opt.timestep)
    for i in range(steps):
        d.mocap_pos[0] = ap.at((i + 1) / steps)[0]
        sim.step()
        c = contacts()
        if (free_mass is None if stop_on_palm is None else stop_on_palm) and \
                sum(fn for _, fn in c.get(palm_link, [])) > 0.5:
            break
    sim.ramp(0.5, G.shape(gtype, side, radius, close=0.6, **skw))
    sim.ramp(0.5, G.shape(gtype, side, radius, close=1.0, **skw))
    sim.ramp(0.3, G.shape(gtype, side, radius, close=1.0, squeeze=squeeze, thumb_squeeze=tsq, **skw),
             mocap={S: (d.mocap_pos[0] + n_in * press, None)} if press else None)
    sim.step(250)
    oid = m.body("obj").id

    def evaluate():
        c = contacts()
        fingers = {f for f in G.LONG if any(k.startswith(f"{S}Hand{SOMA[f]}") and k[-1] in "234" for k in c)}
        thumb = any(k.startswith(f"{S}HandThumb") for k in c)
        palm = palm_link in c
        oid = m.body("obj").id
        Ro, po = d.xmat[oid].reshape(3, 3), d.xpos[oid]
        az_all = sorted(math.degrees(math.atan2(*(Ro.T @ (p - po))[[1, 0]])) % 360 for v in c.values() for p, _ in v)
        gap = 360.0 if not az_all else max(np.diff(np.r_[az_all, az_all[0] + 360]))
        kn = d.xpos[m.body(f"{S}HandPinky2").id] - d.xpos[m.body(f"{S}HandIndex2").id]
        kang = math.degrees(math.acos(min(1.0, abs(kn @ a) / np.linalg.norm(kn))))
        parts = dict(palm=palm, fingers=len(fingers) >= 3, thumb=thumb, wrap=gap <= 180.0, knuckles=kang <= 45.0)
        thz = [float((Ro.T @ (p - po))[2]) + height / 2 for k, v in c.items() if k.startswith(f"{S}HandThumb") for p, _ in v]
        nums = dict(fingers=sorted(fingers), gap=round(float(gap), 1), knuckle_deg=round(kang, 1),
                    thumb_zmax_mm=round(1e3 * max(thz), 1) if thz else None,
                    palm_N=round(sum(fn for _, fn in c.get(palm_link, [])), 2),
                    total_N=round(sum(fn for v in c.values() for _, fn in v), 1))
        return parts, nums

    parts, nums = evaluate()
    if free_mass:
        hid = m.body(f"{S}Hand").id

        def rel():
            Rh = d.xmat[hid].reshape(3, 3)
            return Rh.T @ (d.xpos[oid] - d.xpos[hid]), Rh.T @ d.xmat[oid].reshape(3, 3)
        r0, R0 = rel()
        q1 = G.shape(gtype, side, radius, close=1.0, squeeze=squeeze, thumb_squeeze=tsq, **skw)
        sim.ramp(1.0, q1, mocap={S: (d.mocap_pos[0] + [0, 0, 0.10], None)})
        sim.step(int(2.0 / m.opt.timestep))
        r1, R1 = rel()
        parts_held, nums_held = evaluate()
        nums.update(held_parts=parts_held, held_gap=nums_held["gap"], held_palm_N=nums_held["palm_N"], lift=round(float(d.xpos[oid, 2] - height / 2), 3), slip_mm=round(1e3 * float(np.linalg.norm(r1 - r0)), 1),
                    slip_deg=round(math.degrees(Rotation.from_matrix(R0.T @ R1).magnitude()), 1))
    return parts, nums


def test_taxonomy_complete():
    assert sorted(G.TAXONOMY) == list(range(1, 34))
    assert G.by_name("large diameter").num == 1 and G.by_name("Tripod").num == 14
    assert all(g.kind in ("power", "intermediate", "precision") for g in G.TAXONOMY.values())


def test_shape_adjusts_with_radius():
    small, big = G.shape(2, "R", 0.015), G.shape(1, "R", 0.05)
    for f in G.LONG:
        assert small[f"R_{f}_mcp_flex"] >= big[f"R_{f}_mcp_flex"]
        assert small[f"R_{f}_curl"] > big[f"R_{f}_curl"]
    assert big["R_thumb_cmc_abd"] > small["R_thumb_cmc_abd"]
    for g in (1, 2, 3, 11, 14, 9, 24):
        q = G.shape(g, "L", 0.02 if g in (9, 24) else 0.03)
        assert all(k.startswith("L_") for k in q) and all(np.isfinite(list(q.values())))


def test_approach_geometry():
    a = np.array([0.3, 0.0, 0.954])
    c = np.array([0.1, 0.2, 0.7])
    hand = c + np.array([-0.3, -0.2, 0.1])
    az = G.azimuth_toward(a, c, hand)
    ap = G.approach(1, "R", a, c, 0.034, region=(0.05, az), standoff=0.04, press=0.004, lift=0.05)
    pos0, R0, info = G.palm_frame(1, "R", a, c, 0.034, region=(0.05, az))
    assert np.allclose(ap.contact_pos, pos0) and np.allclose(ap.R, R0)
    assert np.allclose(ap.direction, R0 @ [0, 0, -1.0])                       # along the palm normal
    assert np.allclose(ap.pre_pos - ap.pos, 0.044 * -ap.direction) and abs(ap.distance - 0.044) < 1e-12
    assert np.allclose(ap.at(0)[0], ap.pre_pos) and np.allclose(ap.at(1)[0], ap.pos)
    assert np.allclose(ap.above - ap.pre_pos, [0, 0, 0.05]) and len(ap.waypoints()) == 3
    # the palm faces the side the hand comes from
    v = hand - c
    assert (v - v.dot(info["axis"]) * info["axis"]) @ info["n_out"] > 0


def test_palm_frame_geometry():
    a = np.array([0.0, 0.0, 1.0])
    for side in ("L", "R"):
        pos, R, info = G.palm_frame(1, side, a, (0.1, 0.2, 0.7), 0.034, region=(0.07, 90.0))
        # palm normal (hand -z) points at the axis; thumb (hand -y) has a +axis component
        assert np.dot(R @ [0, 0, -1.0], -info["n_out"]) > 0.999
        assert (R @ [0, -1.0, 0]) @ a > 0.9
        # the object centre line passes through c_hand
        p_axis = np.array([0.1, 0.2, 0.77])
        assert np.linalg.norm(pos + R @ info["c_hand"] - p_axis) < 1e-9


CASES = [
    ("bottle_L", dict(gtype=1, side="L", radius=0.034)),
    ("cup_R", dict(gtype=1, side="R", radius=0.0335, h=0.046, height=0.08, az=-20.0)),
    ("tilted_L", dict(gtype=1, side="L", radius=0.034, axis=(0.5, 0.0, 0.866))),
    ("rod_R", dict(gtype=2, side="R", radius=0.015, h=0.08)),
    ("big_R", dict(gtype=1, side="R", radius=0.045)),
]


@pytest.mark.parametrize("name,kw", CASES, ids=[c[0] for c in CASES])
def test_wrap_satisfies_cyl(name, kw):
    parts, nums = run_wrap(**kw)
    assert all(parts.values()), (parts, nums)


def test_wrap_lifts_free_bottle():
    """A free 0.5 kg bottle on the floor, no assist: the fingers press it into the floor, whose friction keeps it off the
    palm until lift-off (palm 0 N before the lift); lifted, it settles into the palm and all cyl() parts hold."""
    parts, nums = run_wrap(gtype=1, side="L", radius=0.034, h=0.07, height=0.18, free_mass=0.5, az=180.0)
    assert all(nums["held_parts"].values()), nums
    assert nums["lift"] > 0.08 and nums["slip_mm"] < 10, nums


# ---- the real drink_water cup (tapered, open, 0.2 kg, free on a floor) -------------------------------------------------
def _cup_xml(name="cup"):
    from hoigenbench.sim.objects.base import BuildContext
    from hoigenbench.sim.objects.cup import build_cup
    parts = build_cup(name, {}, BuildContext(pos=np.zeros(3), quat=np.array([1.0, 0, 0, 0])))
    return parts.worldbody, parts.constants[name]


def run_cup(shape_kw=None, place_kw=None, h=0.046, az=-20.0, pads=True, use_profile=False, press_sq=0.003,
            path_T=0.12, lift=0.10, hold=2.0):
    """The real cup free on a floor: over-and-down to the standoff, straight approach (G.approach), close along
    shape(close) (thumb-first variants: 11 x path_T for the thumb, then 0.5 + 0.5 s for the fingers), press the palm
    `press_sq` in with the final shape, then lift and hold. Returns {"closed": (parts, nums), "held": (parts, nums)}
    with the rubric's cup gap limit (200 deg) and the cup's tilt (deg)."""
    shape_kw = dict(shape_kw or {})
    place_kw = dict(place_kw or {})
    S, side = "Right", "R"
    xml, const = _cup_xml()
    reg = G.REGIONS["cup.body"]
    if use_profile:
        place_kw["profile"] = reg["profile"]
    r = G.radius_at(reg["profile"], h)
    ap = G.approach(1, side, (0, 0, 1.0), (0, 0, 0), r, region=(h, az), **place_kw)
    start = ap.above if ap.above is not None else ap.pre_pos
    hp = build_hand(S, pads=pads)
    sim = HandSim([hp], wrist_pos={S: tuple(start)}, wrist_quat={S: tuple(Rotation.from_matrix(ap.R).as_quat()[[3, 0, 1, 2]])},
                  extra_worldbody=xml, pads=pads, gravity=True, floor=True)
    m, d = sim.model, sim.data
    emap = sim.hands[0].entity_map
    cid = m.body("cup").id

    class TiltRec:                                     # max cup tilt (deg) over the steps, per phase
        phase, mx = "close", {}

        def before_step(self, m_, d_):
            t = math.degrees(math.acos(min(1.0, d_.xmat[cid][8])))
            self.mx[self.phase] = max(self.mx.get(self.phase, 0.0), t)
    rec = TiltRec()
    sim.hooks.append(rec)
    q0 = G.shape(1, side, r, close=0.0, **shape_kw)
    sim.reset_pose(q0)
    sim.set_targets(q0)
    sim.step(150)
    if ap.above is not None:
        sim.ramp(0.4, q0, mocap={S: (ap.pre_pos, None)})
    sim.ramp(0.7, q0, mocap={S: (ap.pos, None)})
    if shape_kw.get("rim_h") is not None and shape_kw.get("thumb_first", True):
        for c in np.linspace(0.04, 0.4, 10):
            sim.ramp(path_T, G.shape(1, side, r, close=float(c), **shape_kw))
        sim.ramp(0.5, G.shape(1, side, r, close=0.64, **shape_kw))
    else:
        sim.ramp(0.5, G.shape(1, side, r, close=0.6, **shape_kw))
    sim.ramp(0.5, G.shape(1, side, r, close=1.0, **shape_kw))
    sim.ramp(0.3, G.shape(1, side, r, close=1.0, **shape_kw), mocap={S: (ap.pos + ap.direction * press_sq, None)})
    sim.step(250)

    def evaluate():
        c = {}
        for b, pp, fn in sim.contacts("cup"):
            if fn >= 0.05 and b != "world":
                c.setdefault(emap.get(b, b), []).append((pp, fn))
        Rc, pc = d.xmat[cid].reshape(3, 3), d.xpos[cid]
        fingers = {f for f in G.LONG if any(k.startswith(f"{S}Hand{SOMA[f]}") and k[-1] in "234" for k in c)}
        thumb_z = [float((Rc.T @ (pp - pc))[2]) for k, v in c.items() if k.startswith(f"{S}HandThumb") for pp, _ in v]
        az_all = sorted(math.degrees(math.atan2(*(Rc.T @ (pp - pc))[[1, 0]])) % 360 for v in c.values() for pp, _ in v)
        gap = 360.0 if not az_all else max(np.diff(np.r_[az_all, az_all[0] + 360]))
        kn = d.xpos[m.body(f"{S}HandPinky2").id] - d.xpos[m.body(f"{S}HandIndex2").id]
        kang = math.degrees(math.acos(min(1.0, abs(kn @ Rc[:, 2]) / np.linalg.norm(kn))))
        tilt = math.degrees(math.acos(min(1.0, Rc[2, 2])))
        parts = dict(palm=f"{S}Hand" in c, fingers=len(fingers) >= 3, thumb=bool(thumb_z), wrap=gap <= 200.0,
                     knuckles=kang <= 45.0, tilt=tilt <= 5.0)
        nums = dict(fingers=sorted(fingers), gap=round(float(gap), 1), knuckle_deg=round(kang, 1), tilt_deg=round(tilt, 1),
                    palm_N=round(sum(fn for _, fn in c.get(f"{S}Hand", [])), 2),
                    thumb_zmax_mm=round(1e3 * max(thumb_z), 1) if thumb_z else None, rim_mm=round(1e3 * const["rim_z"], 1),
                    total_N=round(sum(fn for v in c.values() for _, fn in v), 1))
        return parts, nums

    closed = evaluate()
    closed[1]["tilt_max_deg"] = round(rec.mx.get("close", 0.0), 1)
    closed[0]["tilt"] = bool(closed[0]["tilt"] and rec.mx.get("close", 0.0) <= 5.0)
    rec.phase = "lift"
    hid = m.body(f"{S}Hand").id

    def rel():
        Rh = d.xmat[hid].reshape(3, 3)
        return Rh.T @ (d.xpos[cid] - d.xpos[hid]), Rh.T @ d.xmat[cid].reshape(3, 3)
    r0, R0 = rel()
    qf = G.shape(1, side, r, close=1.0, **shape_kw)
    sim.ramp(1.0, qf, mocap={S: (d.mocap_pos[0] + [0, 0, lift], None)})
    sim.step(int(hold / m.opt.timestep))
    r1, R1 = rel()
    held = evaluate()
    held[1]["tilt_max_deg"] = round(rec.mx.get("lift", 0.0), 1)
    held[1].update(lift_mm=round(1e3 * float(d.xpos[cid, 2]), 1), slip_mm=round(1e3 * float(np.linalg.norm(r1 - r0)), 1),
                   slip_deg=round(math.degrees(Rotation.from_matrix(R0.T @ R1).magnitude()), 1))
    return {"closed": closed, "held": held}


CUP_VARIANT = G.VARIANTS["cup"]


def test_cup_variant_holds_free_cup():
    """The cup recipe through the library (VARIANTS["cup"]): all 5 cyl parts (cup gap limit 200 deg) and tilt <= 5
    deg (also the max over the whole approach + close) once closed on the free cup, and after a 10 cm lift + 2 s hold."""
    out = run_cup(CUP_VARIANT["shape"], CUP_VARIANT["place"])
    for k in ("closed", "held"):
        parts, nums = out[k]
        assert all(parts.values()), (k, parts, nums)
    assert out["held"][1]["lift_mm"] > 80


def test_plain_wrap_fails_on_cup():
    """Why the variant exists: the plain wrap's thumb lands on the rim (80 mm) and the palm comes off the free cup."""
    out = run_cup(dict(tilt_deg=12.0), dict(tilt_deg=12.0, cx=0.088, standoff=0.04, press=0.010, lift=0.05))
    parts, nums = out["held"]
    assert not parts["palm"] and nums["thumb_zmax_mm"] > 75


def test_short_object_options_backward_compatible():
    base = G.shape(1, "R", 0.034, close=0.7)
    assert base == G.shape(1, "R", 0.034, close=0.7, rim_h=None, index=None, palm_pull=False)
    q = G.shape(1, "R", 0.0335, close=1.0, rim_h=0.034, index="straight", palm_pull=True)
    assert abs(q["R_index_mcp_flex"] - math.radians(20)) < 1e-9 and abs(q["R_ring_curl"] - 2.9) < 1e-9
    assert abs(q["R_thumb_ip_flex"] - math.radians(70)) < 1e-9                       # the under-rim path's end
    q0 = G.shape(1, "R", 0.0335, close=0.0, rim_h=0.034)
    assert abs(q0["R_thumb_cmc_abd"] - math.radians(-30)) < 1e-9                     # tucked behind the palm plane
    qm = G.shape(1, "R", 0.0335, close=0.4, rim_h=0.034)                            # thumb done, fingers still open
    assert abs(qm["R_thumb_ip_flex"] - math.radians(70)) < 1e-9 and qm["R_middle_mcp_flex"] == q0["R_middle_mcp_flex"]
    # taper: the palm normal tilts with the side; zero taper = the plain frame
    p0, R0, i0 = G.palm_frame(1, "R", (0, 0, 1), (0, 0, 0), 0.033, region=(0.046, 0.0))
    p1, R1, i1 = G.palm_frame(1, "R", (0, 0, 1), (0, 0, 0), 0.033, region=(0.046, 0.0), taper_deg=0.0)
    assert np.allclose(p0, p1) and np.allclose(R0, R1)
    p2, R2, i2 = G.palm_frame(1, "R", (0, 0, 1), (0, 0, 0), 0.0, region=(0.046, 0.0), profile=G.REGIONS["cup.body"]["profile"])
    assert 3.0 < i2["taper_deg"] < 5.0 and abs(i2["radius"] - G.radius_at(G.REGIONS["cup.body"]["profile"], 0.046)) < 1e-12
    assert i2["n_out"][2] < -0.05                                                     # outward normal leans down


# ---- tripod (14) on the cap: on the threaded bottle (static, presented at 60 deg) and free on a floor -------------------
PRESENT_AXIS = (0.6124, -0.6124, 0.5)        # left.PRESENT_AXIS: the bottle presented 60 deg off vertical


def run_tripod_lib(mode="bottle", axis=PRESENT_AXIS, h=None, az=0.0, side="R", pads=True, squeeze=0.3, standoff=0.03,
                   turn_deg=0.0, t_turn=2.0, lift=0.0, tripod="ik", radius=0.0152, axis_tilt=None, axis_dir=None,
                   carry=None, shape_kw=None, air_preload=None, cap_mass=0.003, roll_sweep=None, place_kw=None,
                   release=None, release_T=0.4):
    """Place the type-14 grasp with G.approach (down the cap axis), close (open -> contact -> squeeze), score the
    rubric's tripod() parts (tips, only_tips, edge >= 0.8 R, surround gap <= 180) and any hand-bottle contact; then
    optionally turn the wrist about the cap axis (unscrew direction, sampling the parts) or lift (free cap)."""
    from hoigenbench.sim.objects.base import BuildContext
    S = SIDE[side]
    h = G.TRI_H if h is None else h
    hp = build_hand(S, pads=pads)
    if mode == "bottle":
        from hoigenbench.sim.objects.bottle import bottle_dims, build_threaded_bottle
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        base = np.array([0.0, 0.0, 0.3])
        bp = build_threaded_bottle("bottle", {"fill_count": 0}, BuildContext(pos=base, quat=_quat_z_to(a)))
        wb = bp.worldbody.replace('<freejoint name="bottle_free"/>', "")
        extra = dict(extra_contact=bp.contact, extra_equality=bp.equality)
        hooks = bp.hooks
        cap_base = base + a * bottle_dims({"fill_count": 0})["h_seat"]
    else:
        a = np.array([0.0, 0.0, 1.0])
        cap_base = np.zeros(3)
        wb = (f'<body name="cap" pos="0 0 0"><freejoint name="cap_free"/><geom name="cap_g" type="cylinder" '
              f'size="{radius} 0.008" pos="0 0 0.008" mass="{cap_mass}" {PROP}/></body>')
        extra, hooks = {}, []
    ap = G.approach(14, side, a, cap_base, radius, region=(h, az), standoff=standoff, axis_tilt_deg=axis_tilt,
                    axis_tilt_dir_deg=axis_dir, **(place_kw or {}))
    sim = HandSim([hp], hooks=hooks, wrist_pos={S: tuple(ap.pre_pos)},
                  wrist_quat={S: tuple(Rotation.from_matrix(ap.R).as_quat()[[3, 0, 1, 2]])},
                  extra_worldbody=wb, pads=pads, gravity=True, floor=True, **extra)
    m, d = sim.model, sim.data
    emap = sim.hands[0].entity_map
    names = {m.body(i).name for i in range(m.nbody)}
    cap_bodies = [n for n in ("cap", "cap_engaged") if n in names]
    tips = (f"{S}HandThumb3", f"{S}HandIndex4", f"{S}HandMiddle4")
    kw = dict(h=h, tripod=tripod, axis_tilt_deg=axis_tilt, axis_tilt_dir_deg=axis_dir, **(shape_kw or {}))
    q_open = G.shape(14, side, radius, close=0.0, **kw)
    q_cl = G.shape(14, side, radius, close=1.0, **kw)
    q_sq = G.shape(14, side, radius, close=1.0, squeeze=squeeze, **kw)
    if roll_sweep is not None:                         # grip at the start of the roll, sweep it during the turn
        q_r0 = G.shape(14, side, radius, close=1.0, squeeze=squeeze, **{**kw, "roll": roll_sweep[0]})
        q_r1 = G.shape(14, side, radius, close=1.0, squeeze=squeeze, **{**kw, "roll": roll_sweep[1]})
        q_sq = q_r0
    sim.reset_pose(q_open)
    sim.set_targets(q_open)
    sim.step(150)
    sim.ramp(0.6, q_open, mocap={S: (ap.pos, None)})
    sim.ramp(0.6, q_cl)
    sim.ramp(0.5, q_sq)
    sim.step(150)

    def evaluate():
        per, bottle = {}, set()
        frame = None
        for cb in cap_bodies:
            for b, pp, fn in sim.contacts(cb):
                if fn < 0.05 or not b.startswith(f"{S}Hand"):
                    continue
                per.setdefault(emap.get(b, b), []).append((pp, fn))
                frame = frame or cb
        if "bottle" in names:
            bottle = {emap.get(b, b) for b, pp, fn in sim.contacts("bottle") if fn >= 0.05 and b.startswith(f"{S}Hand")}
        fid = m.body(frame or cap_bodies[0]).id
        Rc, pc = d.xmat[fid].reshape(3, 3), d.xpos[fid]
        pts = {}
        for k, v in per.items():
            w = np.array([fn for _, fn in v])
            pts[k] = Rc.T @ ((np.array([pp for pp, _ in v]) * w[:, None]).sum(0) / w.sum() - pc)
        all_tips = all(t in per for t in tips)
        others = sorted(k for k in per if k not in tips)
        rho = {t: float(np.hypot(*pts[t][:2])) for t in tips if t in pts}
        edge = all_tips and all(r >= 0.8 * radius - 1e-9 for r in rho.values())
        az = sorted(math.degrees(math.atan2(pts[t][1], pts[t][0])) % 360 for t in tips if t in pts)
        gap = 360.0 if len(az) < 2 else float(max(np.diff(np.r_[az, az[0] + 360])))
        parts = dict(tips=all_tips, only_tips=not others, edge=edge, surround=gap <= 180.0)
        nums = dict(gap=round(gap, 1), others=others, rho_mm={t[-6:]: round(1e3 * r, 1) for t, r in rho.items()},
                    z_mm={t[-6:]: round(1e3 * float(pts[t][2]), 1) for t in tips if t in pts},
                    tip_N={t[-6:]: round(sum(fn for _, fn in per.get(t, [])), 1) for t in tips}, bottle=sorted(bottle))
        return parts, nums

    out = {"closed": evaluate()}
    has_thread = "bottle_thread_hinge" in {m.joint(i).name for i in range(m.njnt)}
    cap0 = float(d.qpos[m.jnt_qposadr[m.joint("bottle_thread_hinge").id]]) if has_thread else 0.0
    if turn_deg or roll_sweep is not None:
        n = int(t_turn / m.opt.timestep)
        c_mid = cap_base + a * 0.008
        w0, q0 = d.mocap_pos[0].copy(), d.mocap_quat[0].copy()
        held, bott, rows = 0, 0, 0
        tipf = []
        for i in range(n):
            sgm = (i + 1) / n
            sgm = sgm * sgm * (3 - 2 * sgm)
            Rz = Rotation.from_rotvec(a * math.radians(turn_deg) * sgm)        # counter-clockwise seen from above = unscrew
            d.mocap_pos[0] = c_mid + Rz.apply(w0 - c_mid)
            d.mocap_quat[0] = (Rz * Rotation.from_quat(q0[[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
            if roll_sweep is not None:
                sim.set_targets({kk: (1 - sgm) * q_r0[kk] + sgm * q_r1[kk] for kk in q_r0})
            sim.step()
            if i % 10 == 0:
                pp_, nn_ = evaluate()
                rows += 1
                held += all(pp_.values())
                bott += bool(nn_["bottle"])
                tipf.append([nn_["tip_N"][t[-6:]] for t in tips])
        tipf = np.array(tipf)
        out["turn"] = dict(hold_frac=round(held / rows, 3), bottle_frac=round(bott / rows, 3), final=evaluate(),
                           tip_N_median=dict(zip(("thumb", "index", "middle"), np.round(np.median(tipf, 0), 1).tolist())),
                           tip_N_min=dict(zip(("thumb", "index", "middle"), np.round(np.min(tipf, 0), 1).tolist())))
        if has_thread:
            cap1 = float(d.qpos[m.jnt_qposadr[m.joint("bottle_thread_hinge").id]])
            out["turn"]["cap_deg"] = round(math.degrees(cap1), 1)
            out["turn"]["cap_turned_deg"] = round(math.degrees(cap1 - cap0), 1)
            if release is not None:                    # open the hand: "rolled" / "unload+rolled" / "plain"
                rk = {k: v for k, v in kw.items()}

                def tip_az():
                    fid = m.body(cap_bodies[-1]).id
                    Rc, pc = d.xmat[fid].reshape(3, 3), d.xpos[fid]
                    return np.array([math.atan2(*(Rc.T @ (d.xpos[m.body(t).id] - pc))[[1, 0]]) for t in tips])
                a0 = tip_az()
                if release in ("rolled", "unload+rolled") and roll_sweep is not None:
                    if release == "unload+rolled":     # first the pads to the wall (no preload), same azimuths
                        sim.ramp(0.2, G.shape(14, side, radius, close=1.0, **{**rk, "roll": roll_sweep[1], "preload": (0.0, 0.0)}))
                    q_rel = G.shape(14, side, radius, close=0.0, squeeze=squeeze, **{**rk, "roll": roll_sweep[1]})
                else:
                    rk.pop("roll", None)
                    q_rel = G.shape(14, side, radius, close=0.0, **rk)
                sim.ramp(release_T, q_rel)
                sim.step(100)
                cap2 = float(d.qpos[m.jnt_qposadr[m.joint("bottle_thread_hinge").id]])
                out["turn"]["release_deg"] = round(math.degrees(cap2 - cap1), 1)
                out["turn"]["release_tip_az_deg"] = round(math.degrees(float(np.mean(np.angle(np.exp(1j * (tip_az() - a0)))))), 1)
                still = [t[-7:] for t in tips if any(b.startswith(t) and fn > 0.05 for cb in cap_bodies for b, pp, fn in sim.contacts(cb))]
                out["turn"]["release_touching"] = still
    if lift:
        cid = m.body("cap").id
        z0 = float(d.xpos[cid, 2])
        sim.ramp(1.0, q_sq, mocap={S: (d.mocap_pos[0] + np.array([0, 0, lift]), None)})
        sim.step(500)
        out["lifted"] = evaluate()
        out["lifted"][1]["rise_mm"] = round(1e3 * (float(d.xpos[cid, 2]) - z0), 1)
        if air_preload is not None:                    # raise the preload in the air (the cap already held)
            q_sq = G.shape(14, side, radius, close=1.0, **{**kw, "preload": air_preload})
            sim.ramp(0.5, q_sq)
            sim.step(250)
            out["air"] = evaluate()
        if carry:                                      # a brisk carry: (dx, dy, dz) m in T s, smoothstep; sampled
            dxyz, T_c = carry
            tipf, held, rows = [], 0, 0
            p0 = d.mocap_pos[0].copy()
            n = int(T_c / m.opt.timestep)
            for i in range(n + 250):
                sg = min(1.0, (i + 1) / n)
                sg = sg * sg * (3 - 2 * sg)
                d.mocap_pos[0] = p0 + sg * np.asarray(dxyz)
                sim.step()
                if i % 10 == 0:
                    pp_, nn_ = evaluate()
                    rows += 1
                    held += all(pp_.values())
                    tipf.append([nn_["tip_N"][t[-6:]] for t in tips])
            tipf = np.array(tipf)
            out["carry"] = dict(hold_frac=round(held / rows, 3), final=evaluate(),
                                rel_mm=round(1e3 * float(np.linalg.norm(d.xpos[cid] - d.xpos[m.body(f"{S}Hand").id])), 1),
                                tip_N_median=dict(zip(("thumb", "index", "middle"), np.round(np.median(tipf, 0), 1).tolist())),
                                tip_N_min=dict(zip(("thumb", "index", "middle"), np.round(np.min(tipf, 0), 1).tolist())))
    return out


def test_thumb_comfort():
    ok, v = G.thumb_comfort({"R_thumb_ip_flex": math.radians(-19.9), "R_thumb_cmc_opp": math.radians(58.7)})
    assert not ok and any("2 joints at an end" in x[3] for x in v)                   # TRIPOD2's thumb
    ok, v = G.thumb_comfort({f"L_{k}": math.radians(x) for k, x in zip(G.THUMB5, G.THUMB_TUCK)})
    assert not ok                                                                     # the cup's tuck: 2 CMC lower limits
    assert G.thumb_comfort({k: math.radians(v) for k, v in G.THUMB_MID.items()})[0]
    assert all(r == 0 for r in G.thumb_mid_residuals({k: math.radians(v) for k, v in G.THUMB_MID.items()}))


def test_tripod_ik_natural_and_spread():
    """The type-14 shape family (open, contact, 3 mm preload) keeps the thumb in the natural envelope, puts the three
    contacts on the wall at h, <= 130 deg apart (rubric: 180)."""
    for R, gmax, tol in ((0.0152 + G.TRI_OPEN, 145, 0.002), (0.0152, 135, 0.0008), (0.0152 - 0.003, 135, 0.0008)):
        sol = G.tripod_solve(round(R, 5), G.TRI_H)                           # open shape: looser (pads 8 mm out)
        if R > 0.02:      # the open shape: with the 6 deg finger-joint margins the pads open 4-6 mm (not 8) off the wall
            assert sol["gap"] <= gmax and min(sol["rho"]) > 0.0152 + 0.003, sol
            continue
        assert sol["gap"] <= gmax and np.allclose(sol["rho"], R, atol=tol), sol
        assert np.allclose(sol["z"], G.TRI_H, atol=0.0045 if R > 0.02 else 0.003) and min(sol["facing"]) >= 0.33
        assert abs(sol["axis_tilt_deg"] - G.TRI_AXIS_TILT) < 1.0 and abs(sol["axis_tilt_dir_deg"] - G.TRI_AXIS_DIR) < 1.5
        assert min(sol["clear_mm"].values()) > 15.0, sol["clear_mm"]           # link points off cap / neck / shoulder
        assert G.thumb_comfort(sol["q"])[0], G.thumb_comfort(sol["q"])
    for c in (0.0, 1.0):
        assert G.thumb_comfort(G.shape(14, "R", 0.0152, close=c))[0]
    assert G.thumb_comfort(G.shape(14, "R", 0.0152, close=1.0, squeeze=0.3))[0]


@pytest.mark.parametrize("axis", [PRESENT_AXIS, (0, 0, 1.0)], ids=["presented", "upright"])
def test_tripod_on_threaded_cap_unscrews(axis):
    """Cap on the (static) bottle: all tripod parts once closed; during a 60 deg unscrew turn of the wrist >= 90% of
    the sampled frames hold all parts and no hand link touches the bottle (C8)."""
    out = run_tripod_lib("bottle", axis=axis, squeeze=0.3, turn_deg=60)
    assert all(out["closed"][0].values()), out["closed"]
    assert out["turn"]["hold_frac"] >= 0.9 and out["turn"]["bottle_frac"] == 0.0, out["turn"]
    assert out["turn"]["cap_deg"] > 25


@pytest.mark.parametrize("az", [0.0, 120.0, 240.0])
def test_tripod_lifts_free_cap(az):
    out = run_tripod_lib("free", az=az, squeeze=0.3, lift=0.05)
    for k in ("closed", "lifted"):
        assert all(out[k][0].values()), (k, out[k])
    assert out["lifted"][1]["rise_mm"] > 40


def test_natural_wrap_thumb_left_bottle():
    """thumb="natural" (opt-in): the hold's thumb targets (squeeze included) inside the envelope; the left wrap on a
    free 0.5 kg bottle (pads, as in the task) holds all cyl parts after a 10 cm lift with the thumb's highest contact
    >= 10 mm below the real bottle's shoulder (z 150 mm), and on the static bottle / cup."""
    for gt, r in ((1, 0.034), (2, 0.015), (3, 0.034), (11, 0.035)):
        assert G.thumb_comfort(G.shape(gt, "L", r, close=1.0, squeeze=0.25, thumb="natural"), gtype=gt)[0]
    p, n = run_wrap(gtype=1, side="L", radius=0.034, h=0.065, height=0.18, free_mass=0.5, standoff=0.04, pads=True,
                    shape_kw={"thumb": "natural"})
    assert all(n["held_parts"].values()) and n["thumb_zmax_mm"] < 140 and n["lift"] > 0.08, n
    for kw in (dict(side="L", radius=0.034, pads=True), dict(side="R", radius=0.0335, h=0.046, height=0.08, az=-20.0, pads=True)):
        p, n = run_wrap(gtype=1, shape_kw={"thumb": "natural"}, **kw)
        assert all(p.values()), (kw, p, n)


def test_tripod_preload_forces_on_threaded_cap():
    """preload=(thumb, fingers) m with the cap pose fixed (preload_mode "fixed", the default): on the presented threaded
    cap through a 60 deg unscrew turn every tip presses >= 13 N (median) and the grip holds; the thumb stays inside
    the envelope. (The old free-pose preload left the thumb at ~3-7 N.)"""
    q = G.shape(14, "R", 0.0152, close=1.0, preload=(0.016, 0.011))
    assert G.thumb_comfort(q)[0]
    out = run_tripod_lib("bottle", squeeze=0.0, turn_deg=60, shape_kw={"preload": (0.016, 0.011)})
    assert out["turn"]["hold_frac"] >= 0.9 and out["turn"]["bottle_frac"] == 0.0, out["turn"]
    assert min(out["turn"]["tip_N_median"].values()) >= 13.0, out["turn"]["tip_N_median"]


def test_per_grasp_thumb_envelopes():
    tri2 = {f"R_{k}": v for k, v in G.TRIPOD2.items()}
    assert not G.thumb_comfort(tri2, gtype=14)[0]                                    # opp 58.7 > 54, IP -19.9 < -15
    pinch = {"R_thumb_ip_flex": math.radians(-12.0), "R_thumb_mcp_flex": math.radians(10.0)}
    assert G.thumb_comfort(pinch, gtype=9)[0] and not G.thumb_comfort(pinch)[0]      # pulp-pinch IP hyperextension
    assert not G.thumb_comfort({"R_thumb_ip_flex": math.radians(-10.0), "R_thumb_mcp_flex": math.radians(32.0)},
                               envelope="pad")[0]                                    # outside + hitchhiker
    legacy_wrap = G.shape(1, "R", 0.034, thumb="legacy")
    ok_f, _ = G.thumb_comfort(legacy_wrap)
    ok_p, v = G.thumb_comfort(legacy_wrap, gtype=1)
    assert not ok_f and not ok_p and all(x[0] == "thumb_cmc_abd" for x in v)        # IP 41 is fine for power; abd 35 not
    assert G.envelope_for(1) is G.THUMB_ENVELOPES["power"] and G.envelope_for(14) is G.THUMB_ENVELOPES["pad"]


def test_tripod_roll_adds_cap_rotation():
    """In-hand roll: sweeping roll -1 -> +1 during a 60 deg wrist turn turns the presented threaded cap >= 12 deg more
    than the turn alone, all tripod parts held on every sampled frame, no bottle contact; start / end shapes keep the
    thumb in the pad envelope."""
    pl = (0.016, 0.011)
    q0, q1 = G.tripod_roll(0.0152, G.TRI_H, preload=pl)
    assert G.thumb_comfort(q0, envelope="pad")[0] and G.thumb_comfort(q1, envelope="pad")[0]
    base = run_tripod_lib("bottle", squeeze=0.0, turn_deg=60, shape_kw={"preload": pl})
    roll = run_tripod_lib("bottle", squeeze=0.0, turn_deg=60, roll_sweep=(-1.0, 1.0), shape_kw={"preload": pl})
    assert roll["turn"]["hold_frac"] >= 0.95 and roll["turn"]["bottle_frac"] == 0.0, roll["turn"]
    assert roll["turn"]["cap_turned_deg"] - base["turn"]["cap_turned_deg"] >= 12.0, (roll["turn"], base["turn"])


# ---- pad grasps by IK (9, 24, 33, 27, 12) on a free cylinder, from above -------------------------------------------
def run_pad(gtype, radius, height, mass=0.01, h=None, az=0.0, preload=0.002, lift=0.05, pads=True, standoff=0.03,
            open_m=0.006):
    """Place (G.pad_frame, down the object's axis), open -> contact -> preload (the solve at radius - preload), lift
    and hold. Parts: tips (every participating distal link touches), only_tips, edge (contacts at >= 0.8 R),
    spread (two digits: contact azimuths >= 150 deg apart; more: no gap > 180)."""
    S, side = "Right", "R"
    g = G._gtype(gtype)
    digits = G.PAD_DIGITS[g.num]
    h = (height - 0.006) if h is None else h
    hp = build_hand(S, pads=pads)
    wb = (f'<body name="obj" pos="0 0 0"><freejoint name="obj_free"/><geom name="obj_g" type="cylinder" '
          f'size="{radius} {height / 2}" pos="0 0 {height / 2}" mass="{mass}" {PROP}/></body>')
    ap = G.approach(g.num, side, (0, 0, 1.0), (0, 0, 0), radius, region=(h, az), standoff=standoff, press=0.0)
    sim = HandSim([hp], wrist_pos={S: tuple(ap.pre_pos)},
                  wrist_quat={S: tuple(Rotation.from_matrix(ap.R).as_quat()[[3, 0, 1, 2]])},
                  extra_worldbody=wb, pads=pads, gravity=True, floor=True)
    m, d = sim.model, sim.data
    emap = sim.hands[0].entity_map
    soma = {"thumb": "Thumb3", "index": "Index4", "middle": "Middle4", "ring": "Ring4", "little": "Pinky4"}
    tips = [f"{S}Hand{soma[dg]}" for dg in digits]
    q_open = G.shape(g.num, side, radius + open_m - 0.006, close=0.0, h=h, pad="ik")
    q_cl = G.shape(g.num, side, radius, close=1.0, h=h, pad="ik")
    q_sq = G.shape(g.num, side, max(0.002, radius - preload), close=1.0, h=h, pad="ik")
    sim.reset_pose(q_open)
    sim.set_targets(q_open)
    sim.step(150)
    sim.ramp(0.6, q_open, mocap={S: (ap.pos, None)})
    sim.ramp(0.5, q_cl)
    sim.ramp(0.4, q_sq)
    sim.step(150)
    oid = m.body("obj").id

    def evaluate():
        per = {}
        for b, pp, fn in sim.contacts("obj"):
            if fn >= 0.05 and b.startswith(f"{S}Hand"):
                per.setdefault(emap.get(b, b), []).append((pp, fn))
        Rc, pc = d.xmat[oid].reshape(3, 3), d.xpos[oid]
        pts = {}
        for k, v in per.items():
            w = np.array([fn for _, fn in v])
            pts[k] = Rc.T @ ((np.array([pp for pp, _ in v]) * w[:, None]).sum(0) / w.sum() - pc)
        all_tips = all(t in per for t in tips)
        others = sorted(k for k in per if k not in tips)
        edge = all_tips and all(np.hypot(*pts[t][:2]) >= 0.8 * radius for t in tips)
        az_ = [math.degrees(math.atan2(pts[t][1], pts[t][0])) % 360 for t in tips if t in pts]
        if len(digits) == 2:
            spread = len(az_) == 2 and abs((az_[0] - az_[1] + 180) % 360 - 180) >= 150
            gap = None if len(az_) < 2 else round(abs((az_[0] - az_[1] + 180) % 360 - 180), 1)
        else:
            a_ = sorted(az_)
            gap = 360.0 if len(a_) < 2 else float(max(np.diff(np.r_[a_, a_[0] + 360])))
            spread = gap <= 180.0
        parts = dict(tips=all_tips, only_tips=not others, edge=edge, spread=spread)
        nums = dict(gap_or_angle=gap, others=others, tip_N={t[-7:]: round(sum(fn for _, fn in per.get(t, [])), 1) for t in tips},
                    tilt_deg=round(math.degrees(math.acos(min(1.0, d.xmat[oid][8]))), 1))
        return parts, nums

    out = {"closed": evaluate()}
    z0 = float(d.xpos[oid, 2])
    sim.ramp(1.0, q_sq, mocap={S: (d.mocap_pos[0] + np.array([0, 0, lift]), None)})
    sim.step(250)
    out["lifted"] = evaluate()
    out["lifted"][1]["rise_mm"] = round(1e3 * (float(d.xpos[oid, 2]) - z0), 1)
    return out


def run_sphere(gtype=11, radius=0.035, mass=0.15, az=0.0, side="R", pads=True, squeeze=0.25, lift=0.10, standoff=0.03,
               shape_kw=None, press=0.004):
    """Power sphere from above on a free sphere on the floor: approach down, close (fingers 0.6, thumb 1, squeeze),
    lift, hold. Parts: palm, >= 3 fingers, thumb, surround (contact azimuths about the vertical axis: no gap > 180)."""
    S = SIDE[side]
    hp = build_hand(S, pads=pads)
    wb = (f'<body name="obj" pos="0 0 {radius}"><freejoint name="obj_free"/><geom name="obj_g" type="sphere" '
          f'size="{radius}" mass="{mass}" {PROP}/></body>')
    ap = G.approach(gtype, side, (0, 0, 1.0), (0, 0, radius), radius, region=(0.0, az), standoff=standoff, press=press)
    sim = HandSim([hp], wrist_pos={S: tuple(ap.pre_pos)},
                  wrist_quat={S: tuple(Rotation.from_matrix(ap.R).as_quat()[[3, 0, 1, 2]])},
                  extra_worldbody=wb, pads=pads, gravity=True, floor=True)
    m, d = sim.model, sim.data
    emap = sim.hands[0].entity_map
    kw = dict(shape_kw or {})
    sim.reset_pose(G.shape(gtype, side, radius, close=0.0, **kw))
    sim.set_targets(G.shape(gtype, side, radius, close=0.0, **kw))
    sim.step(150)
    sim.ramp(0.6, G.shape(gtype, side, radius, close=0.0, **kw), mocap={S: (ap.pos, None)})
    sim.ramp(0.5, G.shape(gtype, side, radius, close=0.6, **kw))
    sim.ramp(0.5, G.shape(gtype, side, radius, close=1.0, **kw))
    q_sq = G.shape(gtype, side, radius, close=1.0, squeeze=squeeze, **kw)
    sim.ramp(0.3, q_sq)
    sim.step(200)
    oid = m.body("obj").id

    def evaluate():
        c = {}
        for b, pp, fn in sim.contacts("obj"):
            if fn >= 0.05 and b.startswith(f"{S}Hand"):
                c.setdefault(emap.get(b, b), []).append((pp, fn))
        po = d.xpos[oid]
        fingers = {f for f in G.LONG if any(k.startswith(f"{S}Hand{SOMA[f]}") and k[-1] in "234" for k in c)}
        az_all = sorted(math.degrees(math.atan2(*(pp - po)[[1, 0]])) % 360 for v in c.values() for pp, _ in v)
        gap = 360.0 if len(az_all) < 2 else float(max(np.diff(np.r_[az_all, az_all[0] + 360])))
        parts = dict(palm=f"{S}Hand" in c, fingers=len(fingers) >= 3, thumb=any(k.startswith(f"{S}HandThumb") for k in c),
                     surround=gap <= 180.0)
        return parts, dict(fingers=sorted(fingers), gap=round(gap, 1), palm_N=round(sum(fn for _, fn in c.get(f"{S}Hand", [])), 1),
                           total_N=round(sum(fn for v in c.values() for _, fn in v), 1))

    out = {"closed": evaluate()}
    z0 = float(d.xpos[oid, 2])
    sim.ramp(1.0, q_sq, mocap={S: (d.mocap_pos[0] + np.array([0, 0, lift]), None)})
    sim.step(500)
    out["lifted"] = evaluate()
    out["lifted"][1]["rise_mm"] = round(1e3 * (float(d.xpos[oid, 2]) - z0), 1)
    return out


@pytest.mark.parametrize("gt,r,h,m,pl", [(9, 0.008, 0.04, 0.01, 0.002), (24, 0.006, 0.04, 0.005, 0.001), (33, 0.008, 0.04, 0.01, 0.002)])
def test_pad_pinches_lift_free_rod(gt, r, h, m, pl):
    out = run_pad(gt, r, h, m, preload=pl)
    for k in ("closed", "lifted"):
        assert all(out[k][0].values()), (k, out[k])
    assert out["lifted"][1]["rise_mm"] > 40
    assert G.thumb_comfort(G.shape(gt, "R", r, close=1.0, h=h - 0.006), gtype=gt)[0]


@pytest.mark.parametrize("r,m", [(0.035, 0.15), (0.040, 0.2)])
def test_power_sphere_from_above_lifts(r, m):
    out = run_sphere(11, r, m, shape_kw={"thumb": "natural"})
    assert all(out["lifted"][0].values()) and out["lifted"][1]["rise_mm"] > 80, out


def test_taxonomy_validation_flags():
    assert G.TAXONOMY[14].validated == "validated" and G.TAXONOMY[27].validated == "shape"
    assert G.TAXONOMY[19].validated == "" and set(G.VALIDATION) <= set(G.TAXONOMY)


@pytest.mark.parametrize("az", [-20.0, 90.0])
def test_cup_natural_variant(az):
    """VARIANTS["cup_natural"]: thumb (closed, path, tuck) inside the power envelope / off the joint limits, and the free
    tapered cup holds all 5 cyl parts + tilt <= 5 deg closed and lifted."""
    V = G.VARIANTS["cup_natural"]
    q1 = G.shape(1, "R", 0.0326, close=1.0, **V["shape"])
    q0 = G.shape(1, "R", 0.0326, close=0.0, **V["shape"])
    assert G.thumb_comfort(q1, gtype=1)[0] and G.thumb_comfort(q0, gtype=1)[0]
    assert all(G.thumb_comfort({k: math.radians(v) for k, v in zip(G.THUMB5, wp)}, gtype=1)[0]
               for wp in V["shape"]["thumb_path_deg"])
    out = run_cup(V["shape"], V["place"], az=az)
    for k in ("closed", "held"):
        assert all(out[k][0].values()), (k, out[k])


# ---- left wrap on the real (threaded) bottle, free, lifted and presented ---------------------------------------------
def run_bottle(side="L", h=0.045, az=180.0, shape_kw=None, place_kw=None, mass=0.45, pads=True, squeeze=0.25,
               present_tilt=60.0, lift=0.10, standoff=0.04, hold_until_closed=False, assist_weld=False):
    """The real bottle (build_threaded_bottle, no water, body mass `mass`) free on a floor; wrap 1 placed by
    G.approach at contact height h / azimuth az, closed (0.6 -> 1 -> squeeze), lifted, then the hand tilts the bottle
    `present_tilt` deg about a horizontal axis and holds. Parts = drink_water's cyl(L, bottle): palm, >= 3 fingers,
    thumb, wrap gap <= 200, knuckles <= 45, placement (every hand contact below the shoulder z, none on the cap).
    hold_until_closed: the bottle is welded in place during the approach and close, released before the lift (as the
    assist takes it over at the grasp): the result then does not depend on whether the approach tips the bottle,
    which varies with azimuth on its polygonal base. assist_weld: after the close, a compliant hand-bottle weld (the
    assist's HAND_WELD solref 0.02 / solimp 0.95 0.99) carries the bottle as in assist mode."""
    from hoigenbench.sim.objects.base import BuildContext
    from hoigenbench.sim.objects.bottle import bottle_dims, build_threaded_bottle
    S = SIDE[side]
    dims = bottle_dims({"fill_count": 0})
    bp = build_threaded_bottle("bottle", {"fill_count": 0, "bottle_mass": mass}, BuildContext(pos=np.zeros(3)))
    hp = build_hand(S, pads=pads)
    pk = dict(place_kw or {})
    sk = dict(shape_kw or {})
    standoff = pk.pop("standoff", standoff)
    squeeze = sk.pop("squeeze", squeeze)
    ap = G.approach(1, side, (0, 0, 1.0), (0, 0, 0), 0.034, region=(h, az), standoff=standoff, **pk)
    hold_eq = '<weld name="bottle_hold" body1="bottle" active="true"/>' if hold_until_closed else ""
    if assist_weld:
        hold_eq += (f'<weld name="assist_w" body1="{S}Hand" body2="bottle" active="false" solref="0.02 1" '
                    f'solimp="0.95 0.99 0.001"/>')
    sim = HandSim([hp], hooks=bp.hooks, wrist_pos={S: tuple(ap.pre_pos)},
                  wrist_quat={S: tuple(Rotation.from_matrix(ap.R).as_quat()[[3, 0, 1, 2]])},
                  extra_worldbody=bp.worldbody, extra_contact=bp.contact, extra_equality=bp.equality + hold_eq,
                  pads=pads, gravity=True, floor=True)
    m, d = sim.model, sim.data
    emap = sim.hands[0].entity_map
    bid = m.body("bottle").id
    names = {m.body(i).name for i in range(m.nbody)}
    caps = [n for n in ("cap", "cap_engaged") if n in names]
    tilt_kw = {"tilt_deg": pk["tilt_deg"]} if "tilt_deg" in pk else {}
    shp = lambda c, sq=0.0: G.shape(1, side, 0.034, close=c, squeeze=sq, **{**tilt_kw, **sk})
    sim.reset_pose(shp(0.0))
    sim.set_targets(shp(0.0))
    sim.step(150)
    sim.ramp(0.7, shp(0.0), mocap={S: (ap.pos, None)})
    sim.ramp(0.5, shp(0.6))
    sim.ramp(0.5, shp(1.0))
    q_sq = shp(1.0, squeeze)
    sim.ramp(0.3, q_sq)
    if hold_until_closed:
        d.eq_active[m.equality("bottle_hold").id] = 0
    if assist_weld:                                    # relpose = the bottle's pose in the hand frame, now
        import mujoco as _mj
        e = m.equality("assist_w").id
        hb = m.body(f"{S}Hand").id
        Rh, ph = d.xmat[hb].reshape(3, 3), d.xpos[hb]
        rel_p = Rh.T @ (d.xpos[bid] - ph)
        qh_inv = np.zeros(4)
        _mj.mju_negQuat(qh_inv, d.xquat[hb])
        rel_q = np.zeros(4)
        _mj.mju_mulQuat(rel_q, qh_inv, d.xquat[bid])
        m.eq_data[e, :] = 0
        m.eq_data[e, 3:6] = rel_p
        m.eq_data[e, 6:10] = rel_q
        m.eq_data[e, 10] = 1.0
        d.eq_active[e] = 1
    sim.step(200)

    def evaluate():
        c, on_cap = {}, False
        for b, pp, fn in sim.contacts("bottle"):
            if fn >= 0.05 and b.startswith(f"{S}Hand"):
                c.setdefault(emap.get(b, b), []).append((pp, fn))
        for cb in caps:
            on_cap |= any(fn >= 0.05 and b.startswith(f"{S}Hand") for b, pp, fn in sim.contacts(cb))
        Rb, pb = d.xmat[bid].reshape(3, 3), d.xpos[bid]
        loc = {k: [Rb.T @ (pp - pb) for pp, _ in v] for k, v in c.items()}
        fingers = {f for f in G.LONG if any(k.startswith(f"{S}Hand{SOMA[f]}") and k[-1] in "234" for k in c)}
        az_all = sorted(math.degrees(math.atan2(p_[1], p_[0])) % 360 for v in loc.values() for p_ in v)
        gap = 360.0 if len(az_all) < 2 else float(max(np.diff(np.r_[az_all, az_all[0] + 360])))
        zmax = max((p_[2] for v in loc.values() for p_ in v), default=0.0)
        thz = [p_[2] for k, v in loc.items() if k.startswith(f"{S}HandThumb") for p_ in v]
        kn = d.xpos[m.body(f"{S}HandPinky2").id] - d.xpos[m.body(f"{S}HandIndex2").id]
        kang = math.degrees(math.acos(min(1.0, abs(kn @ Rb[:, 2]) / np.linalg.norm(kn))))
        parts = dict(palm=f"{S}Hand" in c, fingers=len(fingers) >= 3, thumb=bool(thz), wrap=gap <= 200.0,
                     knuckles=kang <= 45.0, placement=(zmax < dims["shoulder_z"]) and not on_cap)
        nums = dict(gap=round(gap, 1), palm_N=round(sum(fn for _, fn in c.get(f"{S}Hand", [])), 1),
                    zmax_mm=round(1e3 * zmax, 1), thumb_zmax_mm=round(1e3 * max(thz), 1) if thz else None,
                    on_cap=on_cap, knuckle_deg=round(kang, 1),
                    bottle_tilt_deg=round(math.degrees(math.acos(min(1.0, Rb[2, 2]))), 1),
                    thumb_actual_deg=[round(math.degrees(sim.q(f"{side}_{k}")), 1) for k in G.THUMB5])
        return parts, nums

    out = {"closed": evaluate()}
    hid = m.body(f"{S}Hand").id

    def rel():
        Rh = d.xmat[hid].reshape(3, 3)
        return Rh.T @ (d.xpos[bid] - d.xpos[hid])
    r0 = rel()
    sim.ramp(1.0, q_sq, mocap={S: (d.mocap_pos[0] + np.array([0, 0, lift]), None)})
    sim.step(200)
    out["lifted"] = evaluate()
    if present_tilt:                                   # tilt the bottle as presented: rotate the hand about world y
        c_b = d.xpos[bid].copy()
        w0, q0 = d.mocap_pos[0].copy(), d.mocap_quat[0].copy()
        n = int(1.2 / m.opt.timestep)
        sgn = 1.0 if side == "L" else -1.0
        for i in range(n):
            sg = (i + 1) / n
            sg = sg * sg * (3 - 2 * sg)
            Rr = Rotation.from_rotvec([0.0, sgn * math.radians(present_tilt) * sg, 0.0])
            d.mocap_pos[0] = c_b + Rr.apply(w0 - c_b)
            d.mocap_quat[0] = (Rr * Rotation.from_quat(q0[[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
            sim.step()
        sim.step(500)
        out["presented"] = evaluate()
    out["slip_mm"] = round(1e3 * float(np.linalg.norm(rel() - r0)), 1)
    return out


def test_bottle_natural_left_presented():
    """VARIANTS["bottle_natural_L"]: commanded thumb inside the power envelope; the real bottle (held while closing),
    lifted and tilted 60 deg, keeps every drink_water cyl(L, bottle) part incl. placement, thumb tip <= 140 mm."""
    V = G.VARIANTS["bottle_natural_L"]
    q1 = G.shape(1, "L", 0.034, close=1.0, **V["shape"])
    q0 = G.shape(1, "L", 0.034, close=0.0, **V["shape"])
    assert G.thumb_comfort(q1, gtype=1)[0] and G.thumb_comfort(q0, gtype=1)[0]
    o = run_bottle(h=G.REGIONS[V["region"]]["h"], az=135.0, shape_kw=V["shape"], place_kw=V["place"], hold_until_closed=True)
    for k in ("lifted", "presented"):
        assert all(o[k][0].values()) and o[k][1]["thumb_zmax_mm"] <= 140, (k, o[k])


def test_tripod_screw_variant():
    """variant="screw": cap mid-skirt within 2 mm of TRIPOD2's cap-in-hand point; on the presented threaded cap the
    grip holds through a 60 deg turn with and without roll, the roll adding >= 12 deg; default calls unchanged."""
    s = G.tripod_solve(0.0152, G.TRI_H, cap_pin=G.TRI_SCREW_PIN)
    assert np.linalg.norm(s["c"] + 0.008 * s["u"] - np.array(G.TRI_SCREW_PIN)) < 0.002 and s["gap"] <= 140
    assert G.shape(14, "R", 0.0152, close=1.0) == G.shape(14, "R", 0.0152, close=1.0, variant=None)
    kw = dict(squeeze=0.0, turn_deg=60, shape_kw={"preload": (0.016, 0.011), "variant": "screw"}, place_kw={"variant": "screw"})
    b = run_tripod_lib("bottle", **kw)
    r = run_tripod_lib("bottle", roll_sweep=(-1.0, 1.0), **kw)
    assert all(b["closed"][0].values()) and b["turn"]["hold_frac"] >= 0.9 and r["turn"]["hold_frac"] >= 0.9
    assert b["turn"]["bottle_frac"] == 0.0 and r["turn"]["bottle_frac"] == 0.0
    assert r["turn"]["cap_turned_deg"] - b["turn"]["cap_turned_deg"] >= 12.0


def test_tripod_rolled_open_release():
    """shape(14, close=0, roll=+1) (after unloading the preload at the same roll): releasing a roll stroke does not
    turn the threaded cap back (>= -1 deg; it moves on 2-5 deg); existing roll / open calls unchanged."""
    o = run_tripod_lib("bottle", squeeze=0.0, turn_deg=60, roll_sweep=(-1.0, 1.0), shape_kw={"preload": (0.016, 0.011)},
                       release="unload+rolled")
    assert o["turn"]["release_deg"] >= -1.0, o["turn"]
    q = G.shape(14, "R", 0.0152, close=0.0, roll=1.0, preload=(0.016, 0.011))
    assert G.thumb_comfort(q, envelope="pad")[0]


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/assist_dev/grasps/A")
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    extra = [("medium_wrap_bottle_L", dict(gtype=3, side="L", radius=0.034)),
             ("bottle_L_pads", dict(gtype=1, side="L", radius=0.034, pads=True)),
             ("cup_R_pads", dict(gtype=1, side="R", radius=0.0335, h=0.046, height=0.08, az=-20.0, pads=True)),
             ("lift_bottle_L_0.5kg", dict(gtype=1, side="L", radius=0.034, h=0.07, height=0.18, free_mass=0.5)),
             ("lift_cup_R_0.3kg_pads", dict(gtype=1, side="R", radius=0.0335, h=0.046, height=0.08, free_mass=0.3, pads=True)),
             ("tilted_cup_R_pads", dict(gtype=1, side="R", radius=0.0335, h=0.046, height=0.08, az=-20.0, pads=True, axis=(0.0, 0.5, 0.866)))]
    for name, kw in CASES + extra:
        parts, nums = run_wrap(**kw)
        rows[name] = dict(parts=parts, **nums)
        print(name, parts, nums, flush=True)
    (out / "validation.json").write_text(json.dumps(rows, indent=1, default=str))


# ---- the hand the shapes are solved on (set_subject, 2026-11-13) ------------------------------------------------------
def test_c000_hand_reference_constants():
    """hand_measures' c000 references are c000's measured palm (the shifts are 0 there, so c000 is unchanged)."""
    mcp, depth = G._measures(None)
    assert abs(mcp - G.C000_MCP) < 1e-7 and abs(depth - G.C000_PALM_DEPTH) < 1e-7
    assert G.subject() is None and G.hand_measures()["d_mcp"] == 0.0 and G.hand_measures()["d_palm"] == 0.0


def _smplx_available():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from fixtures.drink_water_v1 import smplx_available
    return smplx_available()


@pytest.mark.skipif(not _smplx_available(), reason="SMPL-X not installed")
def test_set_subject_solves_on_that_hand_and_back():
    """Shapes and placements follow the subject's hand (SMPL-X neutral: MCPs further from the wrist, palm surface nearer
    the hand frame), and set_subject(None) gives c000's results back to the bit."""
    smplx = {"set": "smplx", "version": "v1_1", "id": "neutral"}
    q0, cx0 = G.shape(1, "L", 0.034), G.cyl_cx(0.034)
    p0 = G.palm_frame(1, "L", (0, 0, 1), np.zeros(3), 0.034, region=(0.05, 200.0))[0]
    try:
        assert G.set_subject(smplx) and not G.set_subject(smplx)
        hm = G.hand_measures()
        assert 0.005 < hm["d_mcp"] < 0.03 and -0.012 < hm["d_palm"] < 0.0, hm
        assert abs(G.cyl_cx(0.034) - (cx0 + hm["d_mcp"])) < 1e-12
        q1 = G.shape(1, "L", 0.034)
        assert q1.keys() == q0.keys() and max(abs(q1[k] - q0[k]) for k in q0) > 1e-3      # the chord model's lengths
        tri = G.tripod_solve()
        assert tri["gap"] < 150.0 and np.all(np.abs(np.asarray(tri["rho"]) - G.TRIPOD_R) < 0.004)
    finally:
        G.set_subject(None)
    assert G.subject() is None and G.cyl_cx(0.034) == cx0
    q2 = G.shape(1, "L", 0.034)
    assert all(q2[k] == q0[k] for k in q0)
    assert np.array_equal(G.palm_frame(1, "L", (0, 0, 1), np.zeros(3), 0.034, region=(0.05, 200.0))[0], p0)
