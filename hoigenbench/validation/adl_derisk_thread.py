"""De-risking the drink_water thread WITHOUT the assist (2026-11-13). RIGS, not solutions.

Object-level harness: hoigenbench.sim.objects._standalone (the same `threaded_bottle` builder and ThreadHook the Env
uses, the drink_water bottle params, no water = fill_as_mass, the task's solver options incl. noslip 10), no body.
What moves the cap is a RIG and is labelled per experiment:
  * "kinematic": the cap's free-joint pose is written every physics step along a scripted path (a perfectly stiff
    hand), then no longer written ("let go");
  * "impedance": xfrc_applied on the cap (spring-damper to a scripted pose + a constant downward push + a
    speed-controlled twist torque) - a compliant hand, but an external wrench on the object;
  * "pads": three sphere pads (radius 8 mm, friction 1 / 0.01 / 0.001, condim 4) on radial slide
    joints with a constant-force motor each, on a heavy base whose pose and velocity are written every step (a stiff
    wrist rotating the pads about the cap axis). The bottle is held by a mocap
    weld (the left hand's stand-in). Only the pads' contact friction turns the cap.

A1: set a free cap down on the neck at lateral offset x tilt, let go, record where it settles; then try to catch the
    thread (kinematic CW spin in place; impedance push + CW twist); then a "feel for the thread" descent (2 cm/s
    while turning CW) from 3 mm / 10 deg.
A2: unscrew through pad friction: slip vs normal force per pad, breakaway (from the seat) and running strokes.

Run:  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.adl_derisk_thread [a1|a1feel|env|a2|all]
Out:  results/adl/derisk/thread/{a1,a1_feel,a1_env_crosscheck,a2}.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoigenbench.sim.objects._geom import quat_conj, quat_mul, quat_to_mat, quat_z, twist_angle_z, wrap_pi
from hoigenbench.sim.objects._standalone import TABLE_Z, Gripper, Standalone, build_parts

OUT = Path(__file__).resolve().parents[2] / "results" / "adl" / "derisk" / "thread"
# drink_water's compiled options (task.yaml physics + scene.PHYSICS_DEFAULTS; sim_dt 0.002)
OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="300" '
          'ls_iterations="50" tolerance="1e-8" noslip_iterations="10"')
BOTTLE_XYZ = [0.0, 0.2, TABLE_Z]


def task_bottle_params() -> dict:
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    o = next(o for o in task.spec["scene"]["objects"] if o["type"] == "threaded_bottle")
    return dict(o.get("params") or {})


def quat_axis(axis, ang) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    return np.r_[math.cos(ang / 2), math.sin(ang / 2) * a]


@dataclass
class PadSim(Standalone):
    extra_world: str = ""
    actuator: str = ""

    def compose(self) -> str:
        s = super().compose()
        s = s.replace("</worldbody>", self.extra_world + "\n  </worldbody>", 1)
        return s.replace("</mujoco>", f"<actuator>{self.actuator}</actuator>\n</mujoco>", 1)


def make_sim(engaged: bool, grippers=(), extra_world="", actuator="") -> PadSim:
    params = {**task_bottle_params(), "fill_as_mass": True, "engaged": bool(engaged)}
    parts = build_parts([("threaded_bottle", "bottle", params, BOTTLE_XYZ, None)])
    sim = PadSim(parts, grippers=list(grippers), option=OPTION, extra_world=extra_world, actuator=actuator)
    return sim


class Rig:
    """Common accessors for the bottle / cap / hook of a sim."""

    def __init__(self, sim: PadSim):
        self.sim, self.m, self.d = sim, sim.model, sim.data
        from hoigenbench.sim.objects.bottle import ThreadHook
        self.hook = next(h for h in sim.hooks if isinstance(h, ThreadHook))
        m = self.m
        self.b_bot, self.b_cap = m.body("bottle").id, m.body("cap").id
        j = m.body_jntadr[self.b_cap]
        self.qa, self.va = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.h_free, self.h_seat, self.phi_eng = self.hook.h_free, self.hook.h_seat, self.hook.phi_eng
        self.cap_geoms = set(range(m.body_geomadr[self.b_cap], m.body_geomadr[self.b_cap] + m.body_geomnum[self.b_cap]))
        self.dt = float(m.opt.timestep)

    def bottle_frame(self):
        return self.d.xpos[self.b_bot].copy(), self.d.xquat[self.b_bot].copy()

    def write_cap(self, p_rel, q_rel, v_rel=np.zeros(3), wz_rel=0.0):
        """Kinematic rig: cap pose (and velocity) relative to the bottle written into its free joint."""
        pb, qb = self.bottle_frame()
        Rb = quat_to_mat(qb)
        qc = quat_mul(qb, q_rel)
        qc = qc / np.linalg.norm(qc)
        self.d.qpos[self.qa:self.qa + 3] = pb + Rb @ p_rel
        self.d.qpos[self.qa + 3:self.qa + 7] = qc
        self.d.qvel[self.va:self.va + 3] = Rb @ v_rel
        self.d.qvel[self.va + 3:self.va + 6] = quat_to_mat(qc).T @ (Rb @ np.array([0, 0, wz_rel]))

    def cap_rel(self):
        return self.hook._cap_rel(self.d)

    def state(self) -> dict:
        s = self.hook.state(self.m, self.d)
        return {"engaged": s["engaged"], "offset_mm": 1e3 * s["offset"], "tilt_deg": s["tilt"],
                "dh_mm": 1e3 * (s["h_cap"] - self.h_free), "phi_deg": math.degrees(s["phi"]),
                "yaw_deg": math.degrees(s["yaw_cap"])}

    def in_window(self, s: dict) -> bool:
        return s["tilt_deg"] <= 10.0 and s["offset_mm"] <= 2.0 and -2.0 <= s["dh_mm"] <= 1.0

    def cap_contacts(self) -> list[str]:
        m, d = self.m, self.d
        out = set()
        for i in range(d.ncon):
            c = d.contact[i]
            if c.efc_address < 0:
                continue
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            if (g1 in self.cap_geoms) != (g2 in self.cap_geoms):
                cg, og = (g1, g2) if g1 in self.cap_geoms else (g2, g1)
                cn = m.geom(cg).name.replace("cap_", "").split("_")[0]
                out.add(f"{cn}-{m.geom(og).name.replace('bottle_', '')}")
        return sorted(out)

    def omega_rel(self) -> float:
        m, d, mj = self.m, self.d, self.sim.mj
        w, wb = np.zeros(6), np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.b_cap, w, 0)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.b_bot, wb, 0)
        return float((w[:3] - wb[:3]) @ d.xmat[self.b_bot].reshape(3, 3)[:, 2])


# ---------------------------------------------------------------------------------------------------------------- A1

def tilt_quat(tilt_deg: float) -> np.ndarray:
    """Tilt about the bottle +y: the cap's +x edge (the offset side) is the low edge."""
    return quat_axis([0, 1, 0], math.radians(tilt_deg))


def set_down(rig: Rig, off_mm: float, tilt_deg: float, v_down=0.02, start_dh=0.017, settle_s=0.5) -> dict:
    """Kinematic descent at v_down from h_free + start_dh at the given offset/tilt; let go at the first contact
    (or at h_free + 0.5 mm with no contact); settle_s of free physics. Returns the settled state."""
    q_rel = tilt_quat(tilt_deg)
    x = off_mm / 1000.0
    h = rig.h_free + start_dh
    touch, n = None, 0
    while h > rig.h_free + 0.0005:
        rig.write_cap(np.array([x, 0, h]), q_rel, v_rel=np.array([0, 0, -v_down]))
        rig.sim.step(1)
        n += 1
        cc = rig.cap_contacts()
        if cc:
            touch = {"dh_mm": 1e3 * (h - rig.h_free), "contacts": cc}
            break
        h -= v_down * rig.dt
    if touch is None:
        rig.write_cap(np.array([x, 0, h]), q_rel, v_rel=np.array([0, 0, -v_down]))
    for _ in range(int(settle_s / rig.dt)):
        rig.sim.step(1)
    s = rig.state()
    s["contacts"] = rig.cap_contacts()
    s["in_window"] = rig.in_window(s)
    s["touch"] = touch
    return s


def spin_kinematic(rig: Rig, deg=30.0, secs=0.5) -> dict:
    """Kinematic rig: hold the settled pose, spin the cap CW about the bottle axis direction through its own origin by
    up to `deg` in `secs`; stop writing the moment the thread catches. Engaged 0.3 s later?"""
    p0, q0 = rig.cap_rel()
    nst = int(secs / rig.dt)
    wz = -math.radians(deg) / secs
    caught = None
    for k in range(nst):
        a = -math.radians(deg) * (k + 1) / nst
        rig.write_cap(p0, quat_mul(quat_z(a), q0), wz_rel=wz)
        rig.sim.step(1)
        if rig.hook.engaged:
            caught = -math.degrees(a)
            break
    for _ in range(int(0.3 / rig.dt)):
        rig.sim.step(1)
    s = rig.state()
    return {"caught_at_deg": caught, "engaged_after": s["engaged"], "phi_deg": s["phi_deg"]}


def impedance_turn(rig: Rig, push_N=1.0, speed=1.0, deg=30.0, tau_max=0.05, timeout=1.5) -> dict:
    """Impedance rig (xfrc on the cap): a constant downward push along the bottle axis and a speed-controlled CW
    twist torque (CapTurner's gain schedule), no lateral force, until the cap has turned `deg` CW (pose-based yaw) or
    the timeout. After a catch the wrench goes to `cap_engaged` (the colliders the fingers act on while engaged)."""
    m, d = rig.m, rig.d
    _, q = rig.cap_rel()
    yaw0 = last = twist_angle_z(q)
    turned, caught, t0 = 0.0, None, d.time
    while d.time - t0 < timeout and turned < math.radians(deg):
        axis = d.xmat[rig.b_bot].reshape(3, 3)[:, 2]
        eng = bool(rig.hook.engaged)
        I_eff = 1.0e-5 + (3.3e-4 if eng else 0.0)
        k = (0.15 if eng else 0.5) * I_eff / rig.dt
        # feed-forward: the thread's running torque once engaged; before, the cap's friction on the neck under the
        # push (pair friction 0.6 x push x ~14 mm) x 1.4: a fingertip twist that can actually turn a pressed cap
        ff = -rig.hook.tau_run if eng else -1.4 * 0.6 * (push_N + 0.03) * 0.0145
        tau = float(np.clip(k * (-speed - rig.omega_rel()) + ff, -tau_max, tau_max))
        body = "cap_engaged" if eng else "cap"
        rig.sim.step(1, xfrc={body: np.r_[-push_N * axis, tau * axis]})
        _, q = rig.cap_rel()
        y = twist_angle_z(q)
        turned -= wrap_pi(y - last)
        last = y
        if caught is None and rig.hook.engaged:
            caught = math.degrees(turned)
    s = rig.state()
    s["contacts"] = rig.cap_contacts()
    return {"turned_deg": math.degrees(turned), "caught_at_deg": caught, "engaged_after": s["engaged"],
            "end": s}


def run_a1(offsets=(0, 1, 2, 3, 5, 8), tilts=(0, 5, 10, 15)) -> list[dict]:
    rows = []
    for off in offsets:
        for tilt in tilts:
            t0 = time.time()
            row = {"offset_mm": off, "tilt_deg": tilt}
            rig = Rig(make_sim(engaged=False))
            st = set_down(rig, off, tilt)
            row["settled"] = st
            snap = (rig.d.qpos.copy(), rig.d.qvel.copy(), rig.d.time, rig.hook.get_state(rig.m, rig.d))
            row["spin_kinematic"] = spin_kinematic(rig)
            # restore the settled state for each impedance test (push 0.3 N and 1 N)
            for push, key in ((0.3, "impedance_turn_0.3N"), (1.0, "impedance_turn")):
                rig.d.qpos[:], rig.d.qvel[:], rig.d.time = snap[0], snap[1], snap[2]
                rig.hook.set_state(rig.m, rig.d, snap[3])
                rig.sim.mj.mj_forward(rig.m, rig.d)
                row[key] = impedance_turn(rig, push_N=push)
            row["wall_s"] = round(time.time() - t0, 1)
            s = row["settled"]
            print(f"off {off} tilt {tilt}: settled off {s['offset_mm']:.2f} tilt {s['tilt_deg']:.1f} dh {s['dh_mm']:.2f}"
                  f" win {s['in_window']} touch {s['touch']} rest {s['contacts']} | kin {row['spin_kinematic']} |"
                  f" imp0.3 caught {row['impedance_turn_0.3N']['caught_at_deg']} |"
                  f" imp1 caught {row['impedance_turn']['caught_at_deg']} eng {row['impedance_turn']['engaged_after']}"
                  f" end off {row['impedance_turn']['end']['offset_mm']:.2f} tilt {row['impedance_turn']['end']['tilt_deg']:.1f}"
                  f" dh {row['impedance_turn']['end']['dh_mm']:.2f}  ({row['wall_s']} s)", flush=True)
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------- A1 feel test

def feel_for_thread(off_mm=3.0, tilt_deg=10.0, mode="impedance", v_down=0.02, w_cw=0.5, push_N=1.0,
                    K_lat=100.0, start_dh=0.017, secs=2.0) -> dict:
    """Lower the cap at v_down while turning it CW at w_cw rad/s from (off, tilt). mode "kinematic": the pose is
    written until the first contact, then the cap is let go and nothing else (a stiff hand that stops). mode
    "impedance": xfrc spring-damper to the moving target (lateral K_lat N/m, vertical: the target keeps descending to
    h_free - 2 mm, force capped at push_N), rotational spring to the target orientation (tilt stays at tilt_deg in the
    target: the 'hand' does not correct the tilt), gravity compensated, for `secs`."""
    rig = Rig(make_sim(engaged=False))
    m, d = rig.m, rig.d
    x = off_mm / 1000.0
    q_t0 = tilt_quat(tilt_deg)
    mass = float(m.body_subtreemass[rig.b_cap])
    I = float(m.body_inertia[rig.b_cap][0])
    D_lat = 2 * math.sqrt(K_lat * mass)
    K_r = 0.1
    D_r = 2 * math.sqrt(K_r * I)
    hist, caught, touch = [], None, None
    nst = int(secs / rig.dt)
    # both modes start with the cap held at the start pose, clear of the neck (it begins resting on the thread start)
    rig.write_cap(np.array([x, 0, rig.h_free + start_dh]), q_t0)
    rig.sim.mj.mj_forward(m, d)
    for k in range(nst):
        t = k * rig.dt
        h_t = max(rig.h_free + start_dh - v_down * t, rig.h_free - 0.002)
        a = -w_cw * t
        q_t = quat_mul(quat_z(a), q_t0)
        if mode == "kinematic":
            if touch is None:
                rig.write_cap(np.array([x, 0, h_t]), q_t, v_rel=np.array([0, 0, -v_down]), wz_rel=-w_cw)
                rig.sim.step(1)
                cc = rig.cap_contacts()
                if cc:
                    touch = {"t": t, "dh_mm": 1e3 * (h_t - rig.h_free), "contacts": cc}
            else:
                rig.sim.step(1)
        else:
            pb, qb = rig.bottle_frame()
            Rb = quat_to_mat(qb)
            eng = bool(rig.hook.engaged)
            if eng:     # after the catch: keep twisting CW with a light torque and push (the thread does the rest)
                axis = Rb[:, 2]
                rig.sim.step(1, xfrc={"cap_engaged": np.r_[-push_N * axis, -0.08 * axis]})
            else:
                p_rel, q_rel = rig.cap_rel()
                v = d.qvel[rig.va:rig.va + 3]
                e = np.array([x, 0, 0]) - np.r_[p_rel[0], p_rel[1], 0.0]
                F_lat = K_lat * (Rb @ e) - D_lat * (v - (v @ Rb[:, 2]) * Rb[:, 2])
                ez = h_t - p_rel[2]
                Fz = float(np.clip(K_lat * ez - D_lat * (v @ Rb[:, 2]), -push_N, push_N)) + mass * 9.81
                F = F_lat + Fz * Rb[:, 2]
                # rotational spring to the target orientation (world frame)
                qc = d.xquat[rig.b_cap]
                qe = quat_mul(quat_mul(qb, q_t), quat_conj(qc))
                if qe[0] < 0:
                    qe = -qe
                rv = 2 * qe[1:] * (1.0 if np.linalg.norm(qe[1:]) < 1e-9 else
                                   math.atan2(np.linalg.norm(qe[1:]), qe[0]) / np.linalg.norm(qe[1:]))
                w_world = quat_to_mat(qc) @ d.qvel[rig.va + 3:rig.va + 6]
                tau = K_r * rv - D_r * (w_world - Rb[:, 2] * (-w_cw))
                rig.sim.step(1, xfrc={"cap": np.r_[F, tau]})
                if touch is None and rig.cap_contacts():
                    touch = {"t": t, "dh_mm": 1e3 * (h_t - rig.h_free), "contacts": rig.cap_contacts()}
        if caught is None and rig.hook.engaged:
            caught = {"t": t}
        if k % 25 == 0:
            s = rig.state()
            hist.append([round(t, 3), round(s["offset_mm"], 2), round(s["tilt_deg"], 1), round(s["dh_mm"], 2),
                         int(s["engaged"]), round(s["phi_deg"], 1)])
    s = rig.state()
    s["contacts"] = rig.cap_contacts()
    return {"mode": mode, "off_mm": off_mm, "tilt_deg": tilt_deg, "v_down": v_down, "w_cw": w_cw, "push_N": push_N,
            "K_lat": K_lat, "touch": touch, "caught": caught, "end": s,
            "hist_cols": ["t", "offset_mm", "tilt_deg", "dh_mm", "engaged", "phi_deg"], "hist": hist}


# ---------------------------------------------------------------------------------------------------------------- A2

PAD_R = 0.008


def pad_xml(r_cap: float, z_mid_world: float, center_xy, z_free: bool = False, mu: float = 1.0) -> tuple[str, str]:
    """A mocap carrier on the cap axis with three radial slide pads (inward axis), 120 deg apart."""
    bodies, acts = [], []
    r0 = r_cap + PAD_R + 0.004            # pads start 4 mm off the cap
    for i in range(3):
        a = 2 * math.pi * i / 3
        c, s = math.cos(a), math.sin(a)
        gc = ' gravcomp="1"' if z_free else ''
        zj = (f'<joint name="pad{i}_z" type="slide" axis="0 0 1" range="-0.005 0.005" damping="0.5"/>'
              if z_free else '')
        bodies.append(
            f'<body name="pad{i}" pos="{r0 * c:.6f} {r0 * s:.6f} 0"{gc}>{zj}'
            f'<joint name="pad{i}_slide" type="slide" axis="{-c:.6f} {-s:.6f} 0" range="-0.01 0.02" damping="2" '
            f'armature="0.001"/>'
            f'<geom name="pad{i}_g" type="sphere" size="{PAD_R}" mass="0.005" condim="4" friction="{mu} 0.01 0.001" '
            f'solref="0.004 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1" rgba="0.9 0.6 0.5 1"/>'
            f'</body>')
        acts.append(f'<motor name="pad{i}_m" joint="pad{i}_slide" gear="1" ctrllimited="true" ctrlrange="0 50"/>')
    world = (f'<body name="carrier" mocap="true" pos="{center_xy[0]:.6f} {center_xy[1]:.6f} {z_mid_world:.6f}">'
             f'<geom type="sphere" size="0.002" contype="0" conaffinity="0" rgba="0 1 0 0.3" group="3"/></body>'
             f'<body name="padbase" pos="{center_xy[0]:.6f} {center_xy[1]:.6f} {z_mid_world:.6f}">'
             f'<joint name="padbase_free" type="free"/>'
             # heavy (10 kg, 0.1 kg m^2) so that within one step the pads' friction cannot slow the kinematically
             # driven base (a 50 g base took the friction impulse itself and the cap never turned: rig bug, fixed)
             f'<inertial pos="0 0 0" mass="10" diaginertia="0.1 0.1 0.1"/>'
             + "".join(bodies) + '</body>')
    return world, "".join(acts)


def run_a2(forces=(1, 2, 3, 4, 8, 15, 25), rot_deg=60.0, rot_s=0.5, z_free=False, mu=1.0,
           z_follow=False) -> list[dict]:
    """Per normal force: stroke 1 from the seat (breakaway), pads open, carrier back, stroke 2 (running).
    Pad base vertical: fixed (default: the cap rises 0.53 mm per 60 deg under the pads, so they must slide
    vertically); z_follow: the base rises with the thread (z = z0 + pitch/2pi * phi, a hand that follows the cap);
    z_free: each pad on its own gravity-compensated vertical slide (a vertically compliant fingertip). INVALID as run
    (2026-11-13): the free pads climbed over the cap's top edge (pad centres 19-24 mm above the cap's underside, the
    cap is 16 mm tall; contact normals ~vertical), so they turned the cap from above; numbers kept but not used."""
    from hoigenbench.sim.objects.bottle import bottle_dims
    d0 = bottle_dims({**task_bottle_params(), "fill_as_mass": True})
    z_mid = BOTTLE_XYZ[2] + d0["h_seat"] + 0.5 * d0["cap_h"]
    rows = []
    for Fn in forces:
        t0 = time.time()
        world, acts = pad_xml(d0["R_cap"], z_mid, BOTTLE_XYZ[:2], z_free=z_free, mu=mu)
        # the pad base rides on the mocap carrier through a stiff weld (the hand); the bottle is held by a mocap weld
        sim = make_sim(engaged=True, grippers=[Gripper("gb", "bottle", True)],
                       extra_world=world, actuator=acts)
        # weld padbase to carrier: add via the Standalone gripper mechanism is for objects; do it here by hand
        rig = Rig(sim)
        m, d, mj = rig.m, rig.d, sim.mj
        car = m.body("carrier").mocapid[0]
        pb_id = m.body("padbase").id
        jpb = m.body_jntadr[pb_id]
        qpb, vpb = m.jnt_qposadr[jpb], m.jnt_dofadr[jpb]
        q_car0 = d.mocap_quat[car].copy()
        p_car = d.mocap_pos[car].copy()

        def hold_base(ang):
            """Kinematic rig for the pad base: its free joint follows the carrier rotation exactly (a stiff wrist)."""
            q = quat_mul(quat_z(ang), q_car0)
            d.qpos[qpb:qpb + 3] = p_car + np.array([0, 0, rig.hook.k * float(d.qpos[rig.hook.qh]) if z_follow else 0.0])
            d.qpos[qpb + 3:qpb + 7] = q
            d.qvel[vpb:vpb + 6] = 0.0

        def step(ang, w, ctrl):
            hold_base(ang)
            d.qvel[vpb + 5] = w            # angular velocity about z (local = world z here)
            if z_follow:
                d.qvel[vpb + 2] = rig.hook.k * float(d.qvel[rig.hook.vh])
            d.ctrl[:] = ctrl
            sim.step(1)

        phi = lambda: math.degrees(float(d.qpos[rig.hook.qh]))
        res = {"Fn_per_pad_N": Fn, "pad_z": "free" if z_free else "follow" if z_follow else "fixed", "pad_mu": mu,
               "strokes": []}
        ang = 0.0
        # settle, close pads (ramp force 0.2 s), hold 0.2 s
        for k in range(100):
            step(ang, 0.0, np.zeros(3))
        for k in range(200):
            step(ang, 0.0, np.full(3, Fn * min(1.0, k / 100)))
        for stroke in range(2):
            ph0, a0 = phi(), ang
            nst = int(rot_s / rig.dt)
            w = math.radians(rot_deg) / rot_s
            trace = []
            pad_n = []
            for k in range(nst):
                ang = a0 + math.radians(rot_deg) * (k + 1) / nst
                step(ang, w, np.full(3, Fn))
                if k % 25 == 0 or k == nst - 1:
                    trace.append([round(math.degrees(ang - a0), 1), round(phi() - ph0, 2)])
                # pad normal force on the cap (sum over the 3 pads)
                if k % 25 == 0:
                    pad_n.append(sim.contact_force("pad", "cap"))
            # hold 0.1 s
            for k in range(50):
                step(ang, 0.0, np.full(3, Fn))
            dphi = phi() - ph0
            st = {"stroke": stroke + 1, "phase": "breakaway (from the seat)" if stroke == 0 else "running",
                  "phi_start_deg": ph0, "pad_rot_deg": rot_deg, "cap_turn_deg": dphi,
                  "slip_pct": 100.0 * (1 - dphi / rot_deg), "engaged": bool(rig.hook.engaged),
                  "pad_cap_normal_N_mean": float(np.mean(pad_n)) if pad_n else 0.0, "trace": trace}
            if stroke == 0:
                # within the breakaway zone: pad rotation needed to reach phi = 20 deg
                st["pad_rot_to_phi20_deg"] = next((a for a, p in trace if p + ph0 >= 20.0), None)
            res["strokes"].append(st)
            # open pads, carrier back to 0 (the regrip), close again
            for k in range(100):
                step(ang, 0.0, np.zeros(3))
            for k in range(100):
                ang_k = ang - math.radians(rot_deg) * (k + 1) / 100
                step(ang_k, 0.0, np.zeros(3))
            ang = ang - math.radians(rot_deg)
            for k in range(200):
                step(ang, 0.0, np.full(3, Fn * min(1.0, k / 100)))
        res["wall_s"] = round(time.time() - t0, 1)
        print(f"Fn {Fn}: " + " | ".join(f"s{s['stroke']} phi0 {s['phi_start_deg']:.1f} turn {s['cap_turn_deg']:.1f} "
                                        f"slip {s['slip_pct']:.0f}% N {s['pad_cap_normal_N_mean']:.1f}"
                                        for s in res["strokes"]) + f" ({res['wall_s']} s)", flush=True)
        rows.append(res)
    return rows


class EnvSim:
    """The real Env (drink_water, no water, the cap starting free on the thread start: bottle param engaged=False),
    stepped one physics step at a time with hoigenbench.sim.env.physics_step (body at its init targets, hooks run)
    so the A1 rigs run unchanged on it (cross-check of the object-level harness)."""

    def __init__(self):
        import copy
        import mujoco
        from hoigenbench.sim.env import Env, no_water_overrides
        from hoigenbench.tasks import load_task
        task = load_task("drink_water")
        objs = copy.deepcopy(task.spec["scene"]["objects"])
        for o in objs:
            if o["type"] == "threaded_bottle":
                o["params"] = {**o.get("params", {}), "engaged": False}
        self.env = Env(task, overrides=no_water_overrides(task, {"scene": {"objects": objs}}))
        self.env.reset()
        self.mj = mujoco
        self.model, self.data, self.hooks = self.env.model, self.env.data, self.env.hooks

    def step(self, n: int = 1, xfrc: dict | None = None) -> None:
        from hoigenbench.sim.env import physics_step
        m, d = self.model, self.data
        for _ in range(n):
            if xfrc:
                for body, w in xfrc.items():
                    d.xfrc_applied[m.body(body).id] = w
            physics_step(m, d, self.env.scene.root_dof, self.hooks, 1, None, self.env.act)
        if xfrc:
            for body in xfrc:
                d.xfrc_applied[m.body(body).id] = 0.0


def run_env_crosscheck(cases=((0, 0), (1, 5), (2, 5), (3, 0), (3, 10), (5, 0))) -> list[dict]:
    """A1 set-down + kinematic spin + impedance twist (0.3 N) in the real Env; one Env, re-reset per case."""
    rows = []
    t0 = time.time()
    es = EnvSim()
    print(f"Env built in {time.time() - t0:.0f} s; opt noslip {es.model.opt.noslip_iterations}", flush=True)
    for off, tilt in cases:
        t1 = time.time()
        es.env.reset()
        rig = Rig(es)
        for _ in range(50):        # let the free cap rest on the thread start
            es.step(1)
        st = set_down(rig, off, tilt)
        snap = (rig.d.qpos.copy(), rig.d.qvel.copy(), rig.d.time, rig.hook.get_state(rig.m, rig.d))
        kin = spin_kinematic(rig)
        rig.d.qpos[:], rig.d.qvel[:], rig.d.time = snap[0], snap[1], snap[2]
        rig.hook.set_state(rig.m, rig.d, snap[3])
        es.mj.mj_forward(rig.m, rig.d)
        imp = impedance_turn(rig, push_N=0.3)
        row = {"offset_mm": off, "tilt_deg": tilt, "settled": st, "spin_kinematic": kin, "impedance_turn_0.3N": imp,
               "wall_s": round(time.time() - t1, 1)}
        print(f"ENV off {off} tilt {tilt}: settled off {st['offset_mm']:.2f} tilt {st['tilt_deg']:.1f} dh "
              f"{st['dh_mm']:.2f} win {st['in_window']} | kin caught {kin['caught_at_deg']} | imp0.3 caught "
              f"{imp['caught_at_deg']} ({row['wall_s']} s)", flush=True)
        rows.append(row)
    return rows


def main(argv):
    OUT.mkdir(parents=True, exist_ok=True)
    what = argv[1] if len(argv) > 1 else "all"
    if what in ("a1", "all"):
        rows = run_a1()
        (OUT / "a1.json").write_text(json.dumps(rows, indent=1, default=float))
    if what in ("a1feel", "all"):
        out = []
        cases = [("kinematic", 3.0, 10.0, 100.0, 1.0)]
        for off, tilt in ((3.0, 10.0), (3.0, 5.0), (3.0, 0.0), (2.0, 5.0), (1.0, 5.0), (0.5, 0.0), (0.0, 0.0),
                          (5.0, 5.0)):
            for K, push in ((100.0, 0.3), (100.0, 1.0), (20.0, 0.3)):
                cases.append(("impedance", off, tilt, K, push))
        for mode, off, tilt, K, push in cases:
            r = feel_for_thread(off_mm=off, tilt_deg=tilt, mode=mode, K_lat=K, push_N=push)
            print(mode, off, tilt, "K", K, "push", push, "| touch", r["touch"] and round(r["touch"]["dh_mm"], 2),
                  "caught", r["caught"], "end", {k: (round(r["end"][k], 2) if isinstance(r["end"][k], float)
                                                     else r["end"][k]) for k in
                                                 ("offset_mm", "tilt_deg", "dh_mm", "engaged", "phi_deg", "contacts")},
                  flush=True)
            out.append(r)
        (OUT / "a1_feel.json").write_text(json.dumps(out, indent=1, default=float))
    if what in ("env", "all"):
        rows = run_env_crosscheck()
        (OUT / "a1_env_crosscheck.json").write_text(json.dumps(rows, indent=1, default=float))
    if what in ("a2", "all"):
        rows = []
        for kw in ({}, {"z_follow": True}, {"z_free": True}):
            print("A2", kw or "pads fixed vertically", flush=True)
            rows += run_a2(**kw)
        (OUT / "a2.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv)
