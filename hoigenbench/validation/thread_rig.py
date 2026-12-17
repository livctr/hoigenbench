"""Generic screw-thread rigs (2026-11-14): hoigenbench/sim/objects/thread.py on three parts, driven
only by contact: an A19 bulb into an E26 socket turned by a tripod of fingertip pads, a 70 mm jar lid (GPI-70-400) turned
by three pads on its rim, and an M4 screw driven by a flat driver bit in its slot. RIGS, not solutions: the fingers and
the driver are scripted stand-ins (a carrier turning about the thread axis on a stiff servo, pads pushed radially by
constant-force motors, a light downward press). Output: results/physics/thread/.

Fingers: contact v3's dynamic tip pads as the body builds them (SMPL-X neutral index footprint, 9-sphere ring,
mu(F) = 1.43 F^-0.345 clipped 0.6-1.5, priority 1). Solver: the task's (implicitfast, elliptic cone, impratio 10, CG
300, noslip 10, dt 2 ms).

Experiments (each from the part resting free on the thread start):
  screw_in   the carrier turns in the screwing direction at `rate` deg/s for up to `turns_max` turns; the pads hold a
             constant squeeze; per tick: thread state (engaged, phi), the torque the carrier's servo applies, the
             contact torque on the part about the axis, slip of the pads over the part. Outcome: catch time, seated (phi
             within 1 deg of the seat), the torque at the seat vs the preset's seat_torque, pad slip.
  unscrew    from seated: the carrier turns the other way: breakaway torque, running torque, release at the thread start.
  rest       the part set on the thread start and left alone 3 s (no hand): must NOT catch.

Run:  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.thread_rig all|bulb|jar|screw
Out:  results/physics/thread/<kind>.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "physics" / "thread"
DT = 0.002
OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="300" '
          'ls_iterations="50" tolerance="1e-8" noslip_iterations="10"')
R_SKIN, R_BONE, Z_BONE = 0.0065, 0.004, 0.0025
PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
BASE_Z = 0.3                                  # the seat's height in the world (the base is static)


def _fv(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def _quat_of(R) -> str:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return _fv(q)


# ---------------------------------------------------------------------------------------------------- fixtures

def bulb_fixture():
    """(base geoms XML in the base frame, part XML builder(pos), spec kwargs, grip): a static E26 socket (bore 14 mm,
    as table_lamp.py) with a thread-start ledge, and the catalog's A19 bulb (grasp_object)."""
    from hoigenbench.sim.objects import thread as T
    pre = T.THREADS["E26"]
    h0 = pre["pitch"] * pre["turns"]
    g = [f'<geom name="sock_wall_{i}" type="box" size="0.00175 0.0024 0.014" '
         f'pos="{_fv((0.01575 * math.cos(a), 0.01575 * math.sin(a), 0.0))}" euler="0 0 {a:.9g}" {PROP}/>'
         for i, a in enumerate(np.linspace(0, 2 * math.pi, 20, endpoint=False))]
    g += [f'<geom name="sock_floor" type="cylinder" size="0.014 0.002" pos="0 0 -0.003" {PROP}/>']
    g += T.ledge_ring_geoms("sock_ledge", 0.0118, 0.0141, h0, attr=PROP)

    def part(name, pos):
        from hoigenbench.sim.objects.base import BuildContext
        from hoigenbench.sim.objects.grasp_object import build_grasp_object
        from hoigenbench.sim.objects.thread import floor_part_inertia
        bp = build_grasp_object(name, {"catalog": "light_bulb_a19"}, BuildContext(pos=np.asarray(pos, float)))
        return floor_part_inertia(bp, name)[0]               # a no-op unless the bulb is below the floor
    spec = dict(preset="E26", toggle_geoms=["sock_ledge", "sock_floor", "sock_wall"])
    grip = {"radius": 0.0302, "z": 0.080, "n": 3, "squeeze": 4.0, "press": 0.5, "rate": 90.0}
    return g, part, spec, grip


def jar_fixture():
    """A static jar (body radius 34 mm below the seat, a GPI-70 neck above it whose top is the thread start) and a free
    70 mm lid (a 12 mm disc, 40 g estimate) seated with its underside on the seat plane."""
    from hoigenbench.sim.objects import thread as T
    pre = T.THREADS["GPI-70-400"]
    h0 = pre["pitch"] * pre["turns"]
    g = [f'<geom name="jar_body" type="cylinder" size="0.036 0.04" pos="0 0 -0.0405" {PROP}/>',
         f'<geom name="jar_neck" type="cylinder" size="0.0345 {h0 / 2:.9g}" pos="0 0 {h0 / 2:.9g}" {PROP}/>']

    def part(name, pos):
        from hoigenbench.sim.objects.base import ObjectParts
        xml = (f'<body name="{name}" pos="{_fv(pos)}"><freejoint name="{name}_free"/>'
               f'<geom name="{name}_disc" type="cylinder" size="0.0365 0.006" pos="0 0 0.006" mass="0.04" {PROP} '
               f'rgba="0.8 0.7 0.2 1"/></body>')
        from hoigenbench.sim.objects.thread import floor_part_inertia
        return floor_part_inertia(ObjectParts(name=name, worldbody=xml, entities={name: [name]}), name)[0]
    spec = dict(preset="GPI-70-400", toggle_geoms=["jar_neck"])
    # 3 fingertips need ~25-30 N each to seat a GPI-70 lid at its 2.37 N m preset (3 x mu 0.6 x F x 36.5 mm): the rig
    # squeezes 30 N; screw_in_light shows the 4 N grip failing (a person uses a power grip on a jar lid)
    grip = {"radius": 0.0365, "z": 0.006, "n": 3, "squeeze": 30.0, "press": 1.0, "rate": 90.0}
    return g, part, spec, grip


def screw_fixture():
    """A static block with a 2 mm hole (top at the seat plane minus the head) and an M4 screw: a 5 mm head 3 mm tall with
    a 0.8 mm slot, a 2 mm shank 10 mm long; a ledge in the hole supports the shank tip at the thread start."""
    from hoigenbench.sim.objects import thread as T
    pre = T.THREADS["M4"]
    h0 = pre["pitch"] * pre["turns"]
    g = [f'<geom name="blk_{i}" type="box" size="0.004 0.0021 0.008" '
         f'pos="{_fv((0.0061 * math.cos(a), 0.0061 * math.sin(a), -0.008))}" euler="0 0 {a:.9g}" {PROP}/>'
         for i, a in enumerate(np.linspace(0, 2 * math.pi, 12, endpoint=False))]
    g += T.ledge_ring_geoms("blk_ledge", 0.0012, 0.0021, -0.010 + h0, thickness=0.001, n=12, attr=PROP)

    def part(name, pos):
        from hoigenbench.sim.objects.base import ObjectParts
        # steel on steel in a 0.8 mm slot: a stiff contact (impedance 0.99-0.9995; the props' 0.95-0.99 let a driver
        # blade loaded with ~100-200 N sink 0.8 mm into the slot wall and slip through it)
        a = ('condim="4" friction="0.3 0.005 0.0001" solref="0.004 1" solimp="0.99 0.9995 0.0005" solmix="10" '
             'rgba="0.6 0.6 0.65 1"')
        xml = (f'<body name="{name}" pos="{_fv(pos)}"><freejoint name="{name}_free"/>'
               f'<geom name="{name}_shank" type="cylinder" size="0.002 0.005" pos="0 0 -0.005" mass="0.002" {a}/>'
               f'<geom name="{name}_head_a" type="box" size="0.005 0.0021 0.0015" pos="0 0.0025 0.0015" mass="0.0005" {a}/>'
               f'<geom name="{name}_head_b" type="box" size="0.005 0.0021 0.0015" pos="0 -0.0025 0.0015" mass="0.0005" {a}/>'
               f'<geom name="{name}_head_c" type="box" size="0.005 0.0004 0.0004" pos="0 0 0.0004" mass="0.0001" {a}/>'
               f'</body>')
        from hoigenbench.sim.objects.thread import floor_part_inertia
        return floor_part_inertia(ObjectParts(name=name, worldbody=xml, entities={name: [name]}), name)[0]
    spec = dict(preset="M4", toggle_geoms=["blk_ledge", "blk_"])
    grip = {"driver": True, "press": 10.0, "rate": 360.0}
    return g, part, spec, grip


FIXTURES = {"bulb": bulb_fixture, "jar": jar_fixture, "screw": screw_fixture}


# ---------------------------------------------------------------------------------------------------- the rig

class Rig:
    def __init__(self, kind: str, engaged: bool = False, grip_override: dict | None = None, hand_on: bool = True):
        import mujoco
        from hoigenbench.sim import contact_model as cm
        from hoigenbench.sim.objects import thread as T
        from hoigenbench.sim.pads import PadAnchor, build_pads, runtime_custom_xml, runtime_hook
        self.mj, self.kind = mujoco, kind
        geoms, part_fn, spec_kw, grip = FIXTURES[kind]()
        grip = {**grip, **(grip_override or {})}
        self.grip = grip
        spec = T.ThreadSpec(name="thr", base="base", parts=["part"], engaged="part" if engaged else None, **spec_kw)
        tp = T.build(spec)
        self.info = tp.info
        h0 = tp.info["h_start"]
        seat_w = np.array([0.0, 0.0, BASE_Z])
        part = part_fn("part", seat_w + np.array([0, 0, 0.0 if engaged else h0 + 0.0003]))
        base = f'<body name="base" pos="{_fv(seat_w)}">{"".join(geoms)}{tp.follower_xml}</body>'
        # hand stand-in: a carrier turning about the thread axis, on a vertical slide (a light press)
        fingers, acts, parts = [], [], []
        if hand_on and not grip.get("driver"):
            from hoigenbench.validation.skin_friction_rig import subject_pads
            L, W = subject_pads()["tip"]
            zc = BASE_Z + h0 + grip["z"]
            for k in range(grip["n"]):
                az = 2 * math.pi * k / grip["n"]
                rh = np.array([math.cos(az), math.sin(az), 0.0])
                xf = np.array([0.0, 0.0, -1.0])
                zf = rh
                R = np.column_stack([xf, np.cross(zf, xf), zf])
                an = PadAnchor(body=f"f{k}", entity=f"f{k}", pos=(0.0, 0.0, -R_SKIN), normal=(0.0, 0.0, -1.0),
                               axis=(1.0, 0.0, 0.0), length=L, width=W, kind="tip")
                pp = build_pads([an], cm.pad_params("v3"))
                parts.append(pp)
                p_body = (grip["radius"] + 0.001 + R_SKIN) * rh + np.array([0, 0, zc])
                bone = (f'<geom name="f{k}_bone" type="capsule" size="{R_BONE} {0.4 * L:.6g}" pos="0 0 {Z_BONE}" '
                        f'euler="0 1.5708 0" condim="4" friction="1 0 0" priority="1" solref="0.004 1" '
                        f'solimp="0.98 0.998 0.002" mass="0.006"/>')
                fingers.append(f'<body name="sl{k}" pos="{_fv(p_body - np.array([0, 0, zc]))}">'
                               f'<joint name="sl{k}" type="slide" axis="{_fv(-rh)}" damping="4" armature="0.2"/>'
                               f'<body name="f{k}" quat="{_quat_of(R)}">{bone}{pp.children_xml[an.body]}</body></body>')
                acts.append(f'<motor name="sq{k}" joint="sl{k}" ctrlrange="-100 100"/>')
            hand = (f'<body name="carrier" pos="0 0 {zc:.9g}" gravcomp="1"><joint name="cz" type="slide" axis="0 0 1" '
                    f'damping="2" armature="0.3"/><joint name="carrier" type="hinge" axis="0 0 1" damping="0.05" '
                    f'armature="0.005"/><geom type="sphere" size="0.003" pos="0 0 0.05" mass="0.05" contype="0" '
                    f'conaffinity="0"/>{"".join(fingers)}</body>')
            acts = ['<position name="car" joint="carrier" kp="50" kv="1"/>',
                    '<motor name="press" joint="cz" ctrlrange="-100 100"/>'] + acts
        elif hand_on:
            # a flat driver bit (0.7 x 9 x 3 mm blade, steel on steel mu 0.3 estimate) in the screw's slot, on the carrier
            zc = BASE_Z + h0 + 0.001
            hand = (f'<body name="carrier" pos="0 0 {zc:.9g}" gravcomp="1"><joint name="cz" type="slide" axis="0 0 1" '
                    f'damping="2" armature="0.3"/><joint name="carrier" type="hinge" axis="0 0 1" damping="0.002" '
                    f'armature="0.0005"/><geom name="bit" type="box" size="0.0045 0.00035 0.0015" pos="0 0 0.0018" '
                    f'mass="0.02" condim="4" friction="0.3 0.005 0.0001" solref="0.004 1" solimp="0.99 0.9995 0.0005"/>'
                    f'<geom name="shaft" type="cylinder" size="0.003 0.02" pos="0 0 0.024" mass="0.02" contype="0" '
                    f'conaffinity="0"/></body>')
            acts = ['<position name="car" joint="carrier" kp="200" kv="2"/>',
                    '<motor name="press" joint="cz" ctrlrange="-100 100"/>']
        else:
            hand = ""
        dflt = parts[0].default_xml if parts else ""
        custom = runtime_custom_xml([p["name"] for pp in parts for p in pp.pads]) if parts else ""
        xml = f"""<mujoco model="thread_rig"><compiler angle="radian" autolimits="true"/><option {OPTION}/>
<size memory="100M"/><default>{dflt}</default>{f"<custom>{custom}</custom>" if custom else ""}
<worldbody><geom name="floor" type="plane" size="2 2 0.05"/>{base}{part.worldbody}{hand}</worldbody>
<contact>{"".join(p.contact_xml for p in parts)}</contact>
<equality>{tp.equality_xml}</equality><actuator>{"".join(acts)}</actuator></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        for jn, v in tp.init_qpos.items():
            d.qpos[m.jnt_qposadr[m.joint(jn).id]] = v[0]
        mujoco.mj_forward(m, d)
        self.m, self.d = m, d
        self.hooks = list(tp.hooks)
        if parts:
            ph = runtime_hook(m, parts)
            if ph is not None:
                self.hooks.insert(0, ph)
        for h in self.hooks:
            h.bind(m, d)
            h.reset(m, d)
        self.thread = tp.hooks[0]
        self.hand = bool(hand)
        if self.hand:
            self.a_car, self.a_press = m.actuator("car").id, m.actuator("press").id
            self.q_car = m.jnt_qposadr[m.joint("carrier").id]
            self.a_sq = [m.actuator(f"sq{k}").id for k in range(grip.get("n", 0))] if not grip.get("driver") else []
        self.b_part = m.body("part").id
        self.part_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.b_part}
        self.carrier_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(("carrier", "sl", "f"))}

    def step(self, n: int = 1) -> None:
        m, d = self.m, self.d
        for _ in range(n):
            for h in self.hooks:
                h.before_step(m, d)
            self.mj.mj_step(m, d)
            for h in self.hooks:
                h.after_step(m, d)

    def hand_torque_on_part(self) -> float:
        """Torque (N m) about the thread axis that the hand's contacts put on the part."""
        m, d = self.m, self.d
        f6 = np.zeros(6)
        tz = 0.0
        ax_p = np.array([0.0, 0.0, BASE_Z])
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (c.geom1 in self.part_geoms and b2 in self.carrier_bodies) or (c.geom2 in self.part_geoms and
                                                                               b1 in self.carrier_bodies):
                self.mj.mj_contactForce(m, d, i, f6)
                fr = c.frame.reshape(3, 3)
                fw, tw = fr.T @ f6[:3], fr.T @ f6[3:]
                if c.geom1 in self.part_geoms:              # force on geom2 from geom1: flip to get the force on the part
                    fw, tw = -fw, -tw
                r = c.pos - ax_p
                tz += float(np.cross(r, fw)[2] + tw[2])
        return tz


def _grip(rig: Rig, settle: float = 0.6) -> None:
    g = rig.grip
    rig.d.ctrl[rig.a_press] = -float(g["press"])
    for a in rig.a_sq:
        rig.d.ctrl[a] = float(g["squeeze"])
    rig.step(int(settle / DT))


def screw_in(kind: str, turns_max: float | None = None, grip: dict | None = None) -> dict:
    rig = Rig(kind, engaged=False, grip_override=grip)
    th = rig.thread
    turns_max = turns_max if turns_max is not None else rig.info["turns"] + 1.0
    _grip(rig)
    car0 = float(rig.d.qpos[rig.q_car])
    rate = math.radians(rig.grip["rate"])
    sgn = -1.0                                             # right-hand thread: screwing in = clockwise (negative z)
    rows, t_catch = [], None
    T = turns_max * 2 * math.pi / rate
    seated_t = None
    for i in range(int(T / DT)):
        rig.d.ctrl[rig.a_car] = car0 + sgn * rate * (i + 1) * DT
        rig.step()
        st = th.state(rig.m, rig.d)
        if t_catch is None and st["engaged"]:
            t_catch = (i + 1) * DT
        if i % 10 == 0:
            rows.append({"t": round((i + 1) * DT, 3), "engaged": st["engaged"] is not None, "phi": st["phi"],
                         "carrier_deg": math.degrees(float(rig.d.qpos[rig.q_car]) - car0),
                         "servo_torque": float(rig.d.actuator_force[rig.a_car]),
                         "contact_torque": rig.hand_torque_on_part(), "part_h_mm": 1e3 * st["part"]["h"],
                         "frictionloss": float(rig.m.dof_frictionloss[th.vh])})
        if st["engaged"] is not None and st["phi"] < math.radians(1.0) and seated_t is None:
            seated_t = (i + 1) * DT
        if seated_t is not None and (i + 1) * DT > seated_t + 0.4:
            break
    st = th.state(rig.m, rig.d)
    eng = [r for r in rows if r["engaged"]]
    run = [abs(r["contact_torque"]) for r in eng if r["phi"] > math.radians(rig.info["seat_deg"] + 10)]
    near = [abs(r["contact_torque"]) for r in eng if math.radians(1.0) < r["phi"] < math.radians(8.0)]
    carrier_turns = abs(rows[-1]["carrier_deg"]) / 360 if rows else 0.0
    part_turns = (rig.info["phi_eng"] - st["phi"]) / (2 * math.pi) if st["engaged"] else 0.0
    return {"kind": kind, "preset": rig.info["preset"], "grip": rig.grip, "info": {k: rig.info[k] for k in (
                "pitch", "turns", "h_start", "seat_torque", "seat_deg", "running")},
            "caught_at_s": t_catch, "seated_at_s": seated_t, "seated": seated_t is not None,
            "final_phi_deg": math.degrees(st["phi"]), "engaged": st["engaged"],
            "carrier_turns": round(carrier_turns, 3), "part_turns_engaged": round(part_turns, 3),
            "running_contact_torque_median": float(np.median(run)) if run else None,
            "torque_near_seat_max": float(max(near)) if near else None,
            "rows": rows[::3]}


def unscrew(kind: str, grip: dict | None = None) -> dict:
    rig = Rig(kind, engaged=True, grip_override=grip)
    th = rig.thread
    _grip(rig)
    car0 = float(rig.d.qpos[rig.q_car])
    rate = math.radians(rig.grip["rate"])
    rows, t_rel, peak = [], None, 0.0
    T = (rig.info["turns"] + 0.5) * 2 * math.pi / rate
    for i in range(int(T / DT)):
        rig.d.ctrl[rig.a_car] = car0 + rate * (i + 1) * DT
        rig.step()
        st = th.state(rig.m, rig.d)
        ct = rig.hand_torque_on_part()
        if st["engaged"] is not None:
            peak = max(peak, abs(ct))
        if t_rel is None and st["engaged"] is None:
            t_rel = (i + 1) * DT
        if i % 10 == 0:
            rows.append({"t": round((i + 1) * DT, 3), "engaged": st["engaged"] is not None, "phi": st["phi"],
                         "contact_torque": ct, "part_h_mm": 1e3 * st["part"]["h"]})
        if t_rel is not None and (i + 1) * DT > t_rel + 0.3:
            break
    run = [abs(r["contact_torque"]) for r in rows if r["engaged"] and r["phi"] > math.radians(rig.info["seat_deg"] + 10)]
    return {"kind": kind, "breakaway_peak": peak, "running_median": float(np.median(run)) if run else None,
            "released_at_s": t_rel, "seat_torque": rig.info["seat_torque"], "rows": rows[::3]}


def rest(kind: str, T: float = 3.0) -> dict:
    rig = Rig(kind, engaged=False, hand_on=False)
    th = rig.thread
    s0 = th.state(rig.m, rig.d)["part"]
    rig.step(int(T / DT))
    st = th.state(rig.m, rig.d)
    return {"kind": kind, "engaged_after": st["engaged"], "h_mm": 1e3 * st["part"]["h"], "h0_mm": 1e3 * s0["h"],
            "yaw_drift_deg": math.degrees(wrap(st["part"]["yaw"] - s0["yaw"])), "h_start_mm": 1e3 * rig.info["h_start"]}


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def run_kind(kind: str) -> dict:
    t0 = time.time()
    out = {"rest": rest(kind)}
    print(kind, "rest", out["rest"], f"({time.time() - t0:.0f} s)", flush=True)
    out["screw_in"] = screw_in(kind)
    s = out["screw_in"]
    print(kind, "screw_in: caught", s["caught_at_s"], "seated", s["seated"], "phi", round(s["final_phi_deg"], 2),
          "running", s["running_contact_torque_median"], "near seat max", s["torque_near_seat_max"], "seat_torque",
          s["info"]["seat_torque"], f"({time.time() - t0:.0f} s)", flush=True)
    if kind == "jar":
        out["screw_in_light"] = screw_in(kind, grip={"squeeze": 4.0})
        sl = out["screw_in_light"]
        print(kind, "screw_in with 4 N pads: seated", sl["seated"], "phi", round(sl["final_phi_deg"], 2), flush=True)
    out["unscrew"] = unscrew(kind)
    u = out["unscrew"]
    print(kind, "unscrew: breakaway peak", round(u["breakaway_peak"], 4), "running", u["running_median"], "released",
          u["released_at_s"], f"({time.time() - t0:.0f} s)", flush=True)
    return out


def _save(name: str, data) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.json"
    f.write_text(json.dumps(data, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else
                            (None if x is None else float(x))))
    return f


def main(argv) -> int:
    what = argv[1] if len(argv) > 1 else "all"
    kinds = list(FIXTURES) if what == "all" else [what]
    for k in kinds:
        t0 = time.time()
        data = run_kind(k)
        data["wall_s"] = round(time.time() - t0, 1)
        print("wrote", _save(k, data))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
