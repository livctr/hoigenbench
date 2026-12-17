"""Cap twist rig (2026-11-14): how much torque a tripod of fingertip pads can put on the
drink_water cap, and where a stroke's slip comes from. RIGS, not solutions: what holds and turns the pads is a
scripted stand-in for a hand (labelled per experiment). Output: results/physics/twist/.

The object is the task's own: `threaded_bottle` with drink_water's params (neck_version 2, smooth_walls; no water),
built by hoigenbench.sim.objects.bottle, with a STATIC bottle (the stand-in for the other hand's hold) and the engaged
thread (follower hinge + helix + weld, breakaway 0.12 / running 0.06 N m, the ThreadHook stepping as in the Env).
The solver is the task's (implicitfast, CG 300, elliptic cone, impratio 10, noslip 10, dt 2 ms).

The fingertips are contact v3's dynamic tip pads exactly as the body builds them (hoigenbench.sim.pads.build_pads with
contact_model.pad_params("v3"): 9-sphere ring, progressive pulp, load-dependent friction mu(F) = 1.43 F^-0.345 clipped
0.6-1.5, priority 1), on the SMPL-X neutral right hand's thumb / index / middle tip footprints (18 x 12.7 / 18 x 7.8 /
18 x 8.1 mm), each over a recessed bone capsule. Each finger is a body on a radial slide pushed by a constant-force motor
(the squeeze F), mounted on a carrier that turns about the cap axis (the wrist; a stiff position servo). Optional:
  * finger tilt alpha: the finger points down the cap and inward by alpha (the pad's distal end meets the wall);
  * tangential finger compliance k_t (N/m at the contact radius): a sprung hinge about the cap axis between the carrier
    and each finger (the finger joints yielding under the turning load; human fingertip/finger tangential stiffness
    ~0.5-1 N/mm, Nakazawa et al. 2000 via Delhaye et al. 2014).
Tripod layout as measured on the real hand in the first unscrew runs: thumb at 0 deg, index at 145, middle at 215 (gap 145 / 70 / 145).

Experiments:
  capacity  the cap held fixed (thread friction 10 N m), the carrier turns at 20 deg/s: the friction torque the pads
            transmit at full sliding vs F per pad, against Coulomb sum_i mu(F_i) F_i r_i (r_i the contact radius)
  strokes   the real thread: 3 strokes of 30 deg in 0.5 s each (smoothstep, like the first runs' 30 deg in 0.48 s), re-grip
            between strokes (release, carrier back, re-press): cap turn per stroke vs carrier turn, from the seat
            (breakaway) and in the running zone, vs F, alpha and k_t; per pad: contact-point travel on the cap (pad
            sliding) and the compliance hinge's deflection (finger yield)
  replay    the first runs' real-hand stroke forces and wrist angle (results/adl/twist/<run>/seed0: per-tick tip normal
            forces, the stroke's wrist turn) replayed on the rig's pads: does the force history alone reproduce the
            real hand's slip?

  decompose later real-hand strokes (adl_b2_harness unscrew traces: the pads' contact points in the cap frame,
            finger joint q and commands): per digit, contact-point travel over the cap (sliding) vs in-hand motion
  thread    the thread's torque as a hand feels it (hard squeeze, 20 / 60 / 180 deg/s): breakaway and running

Thread catch (neck_version 3 vs 2; RIGS from hoigenbench/validation/adl_derisk_thread.py / bottle_v2.py: scripted
stand-ins for a hand, xfrc on the cap; out: results/objects/bottle_v3/):
  catch_rest   a free cap set down on the mouth (0-3.5 mm off, 0-4 deg) and left alone for 5 s: does it catch?
  catch_press  bottle_v2's press-while-turning (0.3-10 N) and an unpressed twist (push 0 / 0.1 N): catches and jams
  catch_feel   bottle_v2's held cap lowered while turning (A1.3 grid, 4 holds)
  catch_a1     bottle_v2's dropped cap + kinematic spin + 0.3 / 1 N twists (A1.1-2 grid)

Run:  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.cap_twist_rig capacity|strokes|replay|...
Out:  results/physics/twist/*.json, results/objects/bottle_v3/*.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "physics" / "twist"
DT = 0.002
OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="300" '
          'ls_iterations="50" tolerance="1e-8" noslip_iterations="10"')
SUBJECT = {"set": "smplx", "version": "v1_1", "id": "neutral"}
R_SKIN, R_BONE, Z_BONE = 0.0065, 0.004, 0.0025            # finger frame: skin 6.5 mm below the finger's axis
LAYOUT = {"thumb": 0.0, "index": 145.0, "middle": 215.0}   # azimuths (deg) round the cap, the first runs' tripod
PAD_JOINT = {"thumb": "Thumb3", "index": "Index4", "middle": "Middle4"}


def task_bottle_params() -> dict:
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    o = next(o for o in task.spec["scene"]["objects"] if o["type"] == "threaded_bottle")
    return dict(o.get("params") or {})


def pad_dims() -> dict[str, tuple[float, float]]:
    """(length, width) m of the SMPL-X neutral right hand's thumb / index / middle tip pads."""
    from hoigenbench.sim import hand as H
    g = H.hand_geometry(SUBJECT, "Right", pads=True)
    out = {}
    for pg in g["pads"]:
        if pg["kind"] != "tip":
            continue
        j = H.JOINTS[pg["joint"]]
        for k, v in PAD_JOINT.items():
            if j == v:
                out[k] = (float(pg["length"]), float(pg["width"]))
    return out


def _fv(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def _quat_of(R) -> str:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return _fv(q)


class TwistRig:
    """The static bottle with the engaged cap, three pad fingers on a turning carrier (see the module docstring)."""

    def __init__(self, bottle_extra: dict | None = None, alpha_deg: float = 0.0, k_t: float | None = None,
                 layout: dict | None = None, pads: str = "v3", z_frac: float = 0.55):
        import mujoco
        from hoigenbench.sim import contact_model as cm
        from hoigenbench.sim.objects.base import BuildContext
        from hoigenbench.sim.objects.bottle import ThreadHook, bottle_dims, build_threaded_bottle
        from hoigenbench.sim.pads import PadAnchor, build_pads, runtime_hook
        self.mj = mujoco
        params = {**task_bottle_params(), "fill_count": 0, "engaged": True, **(bottle_extra or {})}
        bp = build_threaded_bottle("bottle", params, BuildContext(pos=np.zeros(3)))
        d_ = bottle_dims(params)
        self.R_cap, self.h_seat, self.cap_h = d_["R_cap"], d_["h_seat"], d_["cap_h"]
        self.z_pad = self.h_seat + z_frac * self.cap_h                 # pad centres at 55 % of the cap's height
        self.layout = dict(layout or LAYOUT)
        dims = pad_dims()
        a = math.radians(alpha_deg)
        pp = cm.pad_params(pads) if pads == "v3" else pads
        fingers, acts, parts = [], [], []
        for name, az in self.layout.items():
            phi = math.radians(az)
            rh = np.array([math.cos(phi), math.sin(phi), 0.0])
            zh = np.array([0.0, 0.0, 1.0])
            xf = -math.cos(a) * zh - math.sin(a) * rh         # distal: down the cap and inward by alpha
            zf = math.cos(a) * rh - math.sin(a) * zh          # dorsal (the pad faces -zf: inward)
            R = np.column_stack([xf, np.cross(zf, xf), zf])
            L, W = dims[name]
            an = PadAnchor(body=f"f_{name}", entity=f"f_{name}", pos=(0.0, 0.0, -R_SKIN), normal=(0.0, 0.0, -1.0),
                           axis=(1.0, 0.0, 0.0), length=L, width=W, kind="tip")
            part = build_pads([an], pp)
            parts.append(part)
            # the pad face centre sits on the wall (radius R_cap + 1 mm at the start: a 1 mm gap), at z_pad
            p_face = (self.R_cap + 0.001) * rh + np.array([0, 0, self.z_pad])
            p_body = p_face + R_SKIN * zf
            bone = (f'<geom name="f_{name}_bone" type="capsule" size="{R_BONE} {0.4 * L:.6g}" pos="0 0 {Z_BONE}" '
                    f'euler="0 1.5708 0" condim="4" friction="1 0 0" priority="1" solref="0.004 1" '
                    f'solimp="0.98 0.998 0.002" mass="0.006"/>')
            inner = (f'<body name="sl_{name}" pos="{_fv(p_body)}" gravcomp="1">'
                     f'<joint name="sl_{name}" type="slide" axis="{_fv(-rh)}" damping="4" armature="0.2"/>'
                     f'<body name="f_{name}" quat="{_quat_of(R)}" gravcomp="1">{bone}{part.children_xml[an.body]}'
                     f'</body></body>')
            if k_t:
                k_rot = float(k_t) * self.R_cap ** 2
                arm = max(2e-5, 8 * k_rot * DT ** 2)
                c = 2 * math.sqrt(k_rot * (arm + 0.01 * self.R_cap ** 2))
                inner = (f'<body name="ft_{name}" gravcomp="1"><joint name="ft_{name}" type="hinge" axis="0 0 1" '
                         f'stiffness="{k_rot:.6g}" damping="{c:.6g}" armature="{arm:.6g}"/>'
                         f'<inertial pos="{_fv(p_body)}" mass="0.001" diaginertia="1e-8 1e-8 1e-8"/>{inner}</body>')
            fingers.append(inner)
            acts.append(f'<motor name="sq_{name}" joint="sl_{name}" ctrlrange="-100 100"/>')
        self.parts = parts
        wb = bp.worldbody.replace('<freejoint name="bottle_free"/>', "")
        xml = f"""<mujoco model="cap_twist_rig"><compiler angle="radian" autolimits="true"/>
<option {OPTION}/><size memory="200M"/>
<default>{parts[0].default_xml}</default>
<asset>{bp.assets}</asset>
<custom>{"".join(p.custom_xml for p in parts[:1])}</custom>
<worldbody>
<body name="carrier" gravcomp="1"><joint name="carrier" type="hinge" axis="0 0 1" damping="0.05" armature="0.005"/>
<geom type="sphere" size="0.003" pos="0 0 0.3" mass="0.05" contype="0" conaffinity="0"/>
{"".join(fingers)}</body>
{wb}
</worldbody>
<contact>{"".join(p.contact_xml for p in parts)}{bp.contact}</contact>
<equality>{bp.equality}</equality>
<actuator><position name="carrier" joint="carrier" kp="50" kv="1"/>{"".join(acts)}</actuator></mujoco>"""
        # the dynamic pads' <custom> lists every pad (one list): rebuild it for all three
        from hoigenbench.sim.pads import runtime_custom_xml
        names = [p["name"] for part in parts for p in part.pads]
        xml = xml.replace(f"<custom>{parts[0].custom_xml}</custom>", f"<custom>{runtime_custom_xml(names)}</custom>")
        self.xml = xml
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        self.m, self.d = m, d
        mujoco.mj_forward(m, d)
        self.hooks = []
        ph = runtime_hook(m, parts)
        if ph is not None:
            self.hooks.append(ph)
        self.thread = next(h for h in bp.hooks if isinstance(h, ThreadHook))
        self.hooks += bp.hooks
        for h in self.hooks:
            h.bind(m, d)
            h.reset(m, d)
        self.a_car = m.actuator("carrier").id
        self.a_sq = {n: m.actuator(f"sq_{n}").id for n in self.layout}
        self.q_car = m.jnt_qposadr[m.joint("carrier").id]
        self.q_ft = {n: m.jnt_qposadr[m.joint(f"ft_{n}").id] for n in self.layout} if k_t else {}
        self.q_sl = {n: m.jnt_qposadr[m.joint(f"sl_{n}").id] for n in self.layout}
        cb = m.body("cap_engaged").id
        self.cap_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == cb}
        self.finger_of = {}                      # geom -> finger, for the finger body and its pad
        for g in range(m.ngeom):
            bn = m.body(m.geom_bodyid[g]).name
            for n in self.layout:
                if bn in (f"f_{n}", f"f_{n}_pad"):
                    self.finger_of[g] = n
        self.f6 = np.zeros(6)

    # -- state
    def step(self, n: int = 1) -> None:
        m, d = self.m, self.d
        for _ in range(n):
            for h in self.hooks:
                h.before_step(m, d)
            self.mj.mj_step(m, d)
            for h in self.hooks:
                if hasattr(h, "after_step"):
                    h.after_step(m, d)

    def phi(self) -> float:
        """Cap thread angle (rad; 0 at the seat, + = unscrewed)."""
        return float(self.d.qpos[self.thread.qh])

    def carrier(self) -> float:
        return float(self.d.qpos[self.q_car])

    def squeeze(self, F: float | dict) -> None:
        for n, a in self.a_sq.items():
            self.d.ctrl[a] = float(F[n] if isinstance(F, dict) else F)

    def contacts(self) -> dict:
        """Per finger: normal force, tangential force, torque on the cap about its axis (z through the origin), the
        force-weighted contact point (world), number of points; plus the total torque."""
        m, d = self.m, self.d
        out = {n: {"N": 0.0, "T": 0.0, "Ft": 0.0, "p": np.zeros(3), "n": 0} for n in self.layout}
        for i in range(d.ncon):
            c = d.contact[i]
            if c.efc_address < 0:
                continue
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            if g1 in self.cap_geoms and g2 in self.finger_of:
                cap_is_2, fn = False, self.finger_of[g2]
            elif g2 in self.cap_geoms and g1 in self.finger_of:
                cap_is_2, fn = True, self.finger_of[g1]
            else:
                continue
            self.mj.mj_contactForce(m, d, i, self.f6)
            fr = c.frame.reshape(3, 3)
            f_w = fr.T @ self.f6[:3]               # force on geom2 from geom1 (world)
            f_cap = f_w if cap_is_2 else -f_w
            r = c.pos.copy()
            o = out[fn]
            o["N"] += float(self.f6[0])
            o["Ft"] += float(math.hypot(self.f6[1], self.f6[2]))
            o["T"] += float(np.cross(r, f_cap)[2])
            o["p"] += self.f6[0] * r
            o["n"] += 1
        for o in out.values():
            if o["N"] > 1e-9:
                o["p"] = o["p"] / o["N"]
        return out

    def mu(self) -> dict:
        from hoigenbench.sim.pads import pad_state
        st = pad_state(self.m, self.d, self.parts)
        out = {}
        for n in self.layout:
            k = [v for kk, v in st.items() if kk.startswith(f"f_{n}")]
            out[n] = float(k[0]["mu"]) if k else float("nan")
        return out

    def grip(self, F, settle: float = 0.5) -> None:
        self.squeeze(F)
        self.step(int(settle / DT))


def _az(p) -> float:
    return math.atan2(float(p[1]), float(p[0]))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------------------------------- capacity

def capacity(F: float, alpha_deg: float = 0.0, rate_deg: float = 20.0, T: float = 1.5, k_t=None) -> dict:
    """Cap fixed (thread friction 10 N m); the carrier turns at rate_deg: transmitted torque (contact torque on the
    cap) vs time; the plateau at full sliding vs Coulomb sum mu(F_i) F_i r_i."""
    rig = TwistRig({"breakaway_torque": 10.0, "running_torque": 10.0}, alpha_deg=alpha_deg, k_t=k_t)
    rig.grip(F, 0.6)
    c0 = rig.contacts()
    mu0 = rig.mu()
    car0 = rig.carrier()
    rows = []
    for i in range(int(T / DT)):
        rig.d.ctrl[rig.a_car] = car0 + math.radians(rate_deg) * (i + 1) * DT
        rig.step()
        if i % 5 == 0:
            c = rig.contacts()
            mu = rig.mu()
            coul = sum(mu[n] * c[n]["N"] * math.hypot(*c[n]["p"][:2]) for n in c)
            rows.append({"t": round((i + 1) * DT, 4), "carrier_deg": math.degrees(rig.carrier() - car0),
                         "torque": sum(v["T"] for v in c.values()), "coulomb": coul,
                         "N": {n: c[n]["N"] for n in c}, "mu": mu})
    tail = rows[len(rows) // 2:]
    tq = float(np.mean([r["torque"] for r in tail]))
    cl = float(np.mean([r["coulomb"] for r in tail]))
    return {"F": F, "alpha_deg": alpha_deg, "k_t": k_t, "torque_sliding": tq, "torque_peak": max(r["torque"] for r in rows),
            "coulomb_measured_N": cl, "coulomb_nominal": 3 * F * float(np.mean(list(mu0.values()))) * rig.R_cap,
            "ratio": tq / cl if cl > 0 else None,
            "N_grip": {n: c0[n]["N"] for n in c0}, "points": {n: c0[n]["n"] for n in c0}, "mu_grip": mu0,
            "r_contact_mm": {n: 1e3 * math.hypot(*c0[n]["p"][:2]) for n in c0}, "rows": rows[::4]}


def run_capacity() -> dict:
    out = []
    for alpha in (0.0, 20.0):
        for F in (1.0, 2.0, 3.0, 4.0, 5.0, 8.0):
            t0 = time.time()
            r = capacity(F, alpha)
            out.append(r)
            print(f"capacity alpha {alpha:4.0f} F {F:4.1f}: sliding {r['torque_sliding']:.4f} N m (peak "
                  f"{r['torque_peak']:.4f}) Coulomb(measured N, mu) {r['coulomb_measured_N']:.4f} ratio "
                  f"{r['ratio']:.3f}; nominal 3 mu F R {r['coulomb_nominal']:.4f}; N {_rd(r['N_grip'])} pts "
                  f"{r['points']} mu {_rd(r['mu_grip'])} ({time.time() - t0:.0f} s)", flush=True)
    return {"rows": out, "breakaway_Nm": 0.12, "running_Nm": 0.06}


def _rd(dct, n=2):
    return {k: round(float(v), n) for k, v in dct.items()}


# ---------------------------------------------------------------------------------------------------- strokes

def strokes(F, alpha_deg: float = 0.0, k_t=None, n: int = 3, stroke_deg: float = 30.0, stroke_s: float = 0.5,
            F_profile=None, bottle_extra: dict | None = None, F_of=None, layout: dict | None = None,
            car_profile=None) -> dict:
    """n strokes on the real thread from the seat; between strokes: release (pads pulled 1 N outward), carrier back,
    re-press. F: per-pad squeeze (N, or dict); F_of(k) -> squeeze of stroke k (0-based) instead; F_profile(t_in_stroke,
    k) -> dict | None overrides the squeeze during the turn; car_profile(t_in_stroke, k) -> carrier turn (deg) | None
    replaces the smoothstep; layout: the pads' azimuths (deg, cap frame)."""
    rig = TwistRig(bottle_extra, alpha_deg=alpha_deg, k_t=k_t, layout=layout)
    res = []
    for k in range(n):
        rig.grip(F if F_of is None else F_of(k), 0.5)
        c0 = rig.contacts()
        phi0, car0 = rig.phi(), rig.carrier()
        loc0 = {nn: _wrap(_az(c0[nn]["p"]) - phi0) for nn in c0}       # contact azimuth in the cap frame
        ft0 = {nn: float(rig.d.qpos[a]) for nn, a in rig.q_ft.items()}
        nst = int(stroke_s / DT)
        Ns, Ts, mins = [], [], {nn: 1e9 for nn in rig.layout}
        for i in range(nst):
            s = (i + 1) / nst
            s = s * s * (3 - 2 * s)
            cp = car_profile((i + 1) * DT, k) if car_profile is not None else None
            rig.d.ctrl[rig.a_car] = car0 + math.radians(stroke_deg * s if cp is None else cp)
            if F_profile is not None:
                fp = F_profile((i + 1) * DT, k)
                if fp is not None:
                    rig.squeeze(fp)
            rig.step()
            if i % 5 == 0:
                c = rig.contacts()
                Ns.append([c[nn]["N"] for nn in rig.layout])
                Ts.append(sum(v["T"] for v in c.values()))
                for nn in rig.layout:
                    mins[nn] = min(mins[nn], c[nn]["N"])
        if car_profile is None or car_profile(stroke_s, k) is None:
            rig.d.ctrl[rig.a_car] = car0 + math.radians(stroke_deg)
        rig.step(int(0.1 / DT))
        c1 = rig.contacts()
        phi1, car1 = rig.phi(), rig.carrier()
        loc1 = {nn: _wrap(_az(c1[nn]["p"]) - phi1) for nn in c1}
        ft1 = {nn: float(rig.d.qpos[a]) for nn, a in rig.q_ft.items()}
        cap = math.degrees(phi1 - phi0)
        car = math.degrees(car1 - car0)
        row = {"k": k + 1, "phi0_deg": math.degrees(phi0), "carrier_deg": car, "cap_deg": cap,
               "slip": 1 - cap / car if car else None,
               "pad_slide_deg": {nn: math.degrees(_wrap(loc1[nn] - loc0[nn])) for nn in loc0},
               "finger_yield_deg": {nn: math.degrees(ft1[nn] - ft0[nn]) for nn in ft0},
               "N_mean": dict(zip(rig.layout, np.mean(Ns, axis=0).round(3).tolist())), "N_min": mins,
               "torque_max": float(max(Ts)), "torque_mean": float(np.mean(Ts))}
        res.append(row)
        # re-grip: release, carrier back, (the next loop re-presses)
        rig.squeeze(-1.0)
        rig.step(int(0.15 / DT))
        rig.d.ctrl[rig.a_car] = car0
        rig.step(int(0.25 / DT))
    return {"F": F, "alpha_deg": alpha_deg, "k_t": k_t, "stroke_deg": stroke_deg, "stroke_s": stroke_s, "strokes": res}


def run_strokes() -> dict:
    out = []
    cases = [(F, 0.0, None) for F in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0)]
    cases += [(F, 20.0, None) for F in (2.0, 3.0, 4.0)]
    cases += [(F, 0.0, kt) for F in (2.0, 3.0, 4.0) for kt in (1000.0, 500.0, 250.0)]
    for F, alpha, kt in cases:
        t0 = time.time()
        r = strokes(F, alpha, kt)
        out.append(r)
        for s in r["strokes"]:
            print(f"strokes F {F:3.1f} alpha {alpha:3.0f} k_t {kt}: #{s['k']} phi0 {s['phi0_deg']:5.1f} cap "
                  f"{s['cap_deg']:5.1f} / {s['carrier_deg']:4.1f} (slip {100 * s['slip']:5.1f} %) pad slide "
                  f"{_rd(s['pad_slide_deg'], 1)} yield {_rd(s['finger_yield_deg'], 1)} N mean {s['N_mean']} min "
                  f"{_rd(s['N_min'])} T max {s['torque_max']:.3f}", flush=True)
        print(f"   ({time.time() - t0:.0f} s)", flush=True)
    return {"rows": out}


# ---------------------------------------------------------------------------------------------------- replay

def replay_profile(run: str, k: int) -> tuple[list, list, float, float]:
    """(tick times rel. to the stroke start, per-tick [thumb, index, middle] normal forces, wrist turn deg, cap turn deg)
    of stroke k of an early twist harness run."""
    m = json.loads((ROOT / "results" / "adl" / "twist" / run / "seed0" / "metrics.json").read_text())
    s = next(x for x in m["skill_strokes"] if x["k"] == k)
    t = [tk["t"] - s["ticks"][0]["t"] for tk in s["ticks"]]
    Fs = [tk["F"] for tk in s["ticks"]]
    return t, Fs, float(s["wrist_meas_deg"]), float(s["object_deg"])


def replay_extra(run: str, k: int) -> tuple[list | None, dict | None]:
    """Round-2 traces (adl_b2_harness unscrew): the per-tick wrist azimuth of stroke k ("az", deg) and the pads'
    azimuths in the cap frame at the stroke's start (trace "pads", force-weighted contact points)."""
    base = ROOT / "results" / "adl" / "twist" / run / "seed0"
    m = json.loads((base / "metrics.json").read_text())
    s = next(x for x in m["skill_strokes"] if x["k"] == k)
    az = [tk.get("az") for tk in s["ticks"]]
    az = az if all(a is not None for a in az) else None
    layout = None
    tr = base / "trace.json"
    if tr.exists():
        rows = [r for r in json.loads(tr.read_text()) if r["t"] >= s["t0"] - 1e-9 and r.get("pads")
                and all(d in r["pads"] for d in LAYOUT)]
        if rows:
            layout = {d: math.degrees(math.atan2(rows[0]["pads"][d][1], rows[0]["pads"][d][0])) for d in LAYOUT}
    return az, layout


REPLAY_RUNS = (("t5_E6", (1, 2, 3)), ("t5_E4", (1, 2, 3)), ("r2_q_h60_10", (1,)), ("r2_k_noroll40", (1,)),
               ("r2_j_noroll80", (1,)), ("r2_h_L40_h60_depth80", (1,)), ("r2_g_L40_h60_sat80", (1,)))


def run_replay(runs=REPLAY_RUNS) -> dict:
    """Each recorded stroke k: k-1 firm strokes (6 N per pad) of the same wrist angle bring the thread to about the
    real stroke's start angle, then stroke k with the rig's pads squeezed by the recorded per-tick normal forces (held
    per 1/60 s tick; "recorded") or by their per-digit means held constant ("mean"); the carrier turns the recorded
    wrist angle over the stroke's duration (smoothstep)."""
    out = []
    names = list(LAYOUT)
    for run, ks in runs:
        for k in ks:
            t, Fs, wrist, cap_real = replay_profile(run, k)
            az, layout = replay_extra(run, k)
            T = t[-1] + 1 / 60
            Fa = np.array(Fs)
            firm = {nn: 6.0 for nn in names}

            def carp(tt, kk, az=az, t=t, k=k):
                if az is None or kk != k - 1:
                    return None
                return float(np.interp(tt, np.asarray(t) + 1 / 60, az))

            def prof(tt, kk, Fa=Fa, t=t, k=k):
                if kk != k - 1:
                    return None
                i = min(int(np.searchsorted(t, tt, side="right")) - 1, len(t) - 1)
                return dict(zip(names, Fa[max(i, 0)].tolist()))
            rows = {}
            for label, Fk, fp in (("recorded", dict(zip(names, Fa[0].tolist())), prof),
                                  ("mean", dict(zip(names, Fa.mean(axis=0).tolist())), None)):
                res = strokes(None, n=k, stroke_deg=wrist, stroke_s=T, F_profile=fp, layout=layout, car_profile=carp,
                              F_of=lambda kk, Fk=Fk, k=k: Fk if kk == k - 1 else firm)
                s = res["strokes"][-1]
                rows[label] = {kk: s[kk] for kk in ("cap_deg", "carrier_deg", "slip", "phi0_deg", "pad_slide_deg",
                                                    "N_mean", "N_min", "torque_max")}
            out.append({"run": run, "k": k, "wrist_deg": wrist, "cap_real_deg": cap_real, "layout": layout,
                        "az_recorded": az is not None,
                        "slip_real": 1 - cap_real / wrist, "F_mean": Fa.mean(axis=0).round(2).tolist(),
                        "F_min": Fa.min(axis=0).round(2).tolist(), "T_s": T, "rig": rows})
            print(f"replay {run} #{k}: real cap {cap_real:.1f} / wrist {wrist:.1f} (slip {100 * (1 - cap_real / wrist):.0f} %)"
                  f" F mean {Fa.mean(axis=0).round(2).tolist()} min {Fa.min(axis=0).round(2).tolist()} | rig, recorded"
                  f" forces: cap {rows['recorded']['cap_deg']:.1f} (slip {100 * rows['recorded']['slip']:.0f} %, from phi"
                  f" {rows['recorded']['phi0_deg']:.0f}); mean forces: cap {rows['mean']['cap_deg']:.1f} (slip"
                  f" {100 * rows['mean']['slip']:.0f} %)", flush=True)
    return {"rows": out}


# ---------------------------------------------------------------------------------------------------- thread torque

def thread_torque(rate_deg: float = 20.0, turn_deg: float = 60.0, F: float = 12.0, bottle_extra: dict | None = None,
                  n: int = 2) -> dict:
    """The thread's resisting torque as a hand feels it: the pads squeeze hard (F per pad, no slip), the carrier turns
    `turn_deg` at `rate_deg` (constant speed after a 0.05 s ramp), n strokes from the seat with a re-grip between them;
    torque = the pads' contact torque on the cap. Peak (breakaway) and the running level (mean over the stroke's last
    half), vs the thread angle."""
    rig = TwistRig(bottle_extra)
    rows, out = [], []
    for k in range(n):
        rig.grip(F, 0.4)
        car0, phi0 = rig.carrier(), rig.phi()
        T = turn_deg / rate_deg
        nst = int(T / DT)
        tr = []
        for i in range(nst):
            tt = (i + 1) * DT
            a = rate_deg * (tt - 0.025) if tt > 0.05 else rate_deg * tt * tt / 0.1
            rig.d.ctrl[rig.a_car] = car0 + math.radians(min(a, turn_deg))
            rig.step()
            c = rig.contacts()
            tr.append((math.degrees(rig.phi()), sum(v["T"] for v in c.values())))
        tr = np.array(tr)
        half = tr[len(tr) // 2:]
        out.append({"k": k + 1, "phi0_deg": math.degrees(phi0), "phi1_deg": float(tr[-1, 0]),
                    "peak_Nm": float(tr[:, 1].max()), "running_Nm": float(half[:, 1].mean()),
                    "trace": tr[::10].round(5).tolist()})
        rig.squeeze(-1.0)
        rig.step(int(0.15 / DT))
        rig.d.ctrl[rig.a_car] = car0
        rig.step(int(0.25 / DT))
    return {"rate_deg_s": rate_deg, "F": F, "strokes": out}


def run_thread() -> dict:
    rows = []
    for rate in (20.0, 60.0, 180.0):
        r = thread_torque(rate)
        rows.append(r)
        for s in r["strokes"]:
            print(f"thread rate {rate:5.0f} deg/s #{s['k']}: phi {s['phi0_deg']:5.1f}->{s['phi1_deg']:5.1f} peak "
                  f"{s['peak_Nm']:.4f} running {s['running_Nm']:.4f} N m", flush=True)
    return {"rows": rows, "model": {"breakaway_Nm": 0.12, "breakaway_deg": 20.0, "running_Nm": 0.06,
                                    "damping_Nms": 0.002, "hinge_armature": 3e-4}}


# ---------------------------------------------------------------------------------------------------- decompose

def _qmat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _yaw_rel(Ra, Rb) -> float:
    Rr = Rb.T @ Ra
    return math.atan2(Rr[1, 0] - Rr[0, 1], Rr[0, 0] + Rr[1, 1])


def decompose_run(run: str) -> list[dict]:
    """Per stroke of a later harness run (adl_b2_harness unscrew; trace every 3rd tick with the pads' force-weighted
    contact points in the cap frame, finger joint q and commands): the hand's turn about the bottle axis, the cap's
    turn, and per digit: the contact point's travel over the cap (pad sliding), its travel in the world, the travel a
    point rigidly attached to the hand would have made (hand-rigid), the in-hand motion (world - hand-rigid: commanded
    finger motion + yield), and the change of each finger joint's servo error (q - command, deg: the yield)."""
    base = ROOT / "results" / "adl" / "twist" / run / "seed0"
    t = json.loads((base / "trace.json").read_text())
    m = json.loads((base / "metrics.json").read_text())
    out = []
    for s in m.get("skill_strokes") or []:
        rows = [r for r in t if s["t0"] <= r["t"] <= s["t1"] and r.get("pads") and all(k in r["pads"] for k in LAYOUT)]
        if len(rows) < 2:
            continue
        r0, r1 = rows[0], rows[-1]
        Rb0, Rb1 = _qmat(r0["bottle_q"]), _qmat(r1["bottle_q"])
        Rc0, Rc1 = _qmat(r0["cap_q"]), _qmat(r1["cap_q"])
        Rh0, Rh1 = _qmat(r0["hand_q"]), _qmat(r1["hand_q"])
        cp0, cp1 = np.array(r0["cap_p"]), np.array(r1["cap_p"])
        hp0, hp1 = np.array(r0["hand_p"]), np.array(r1["hand_p"])
        az = lambda w: math.atan2(*(Rb0.T @ (w - cp0))[1::-1])
        dig = {}
        for d in LAYOUT:
            l0, l1 = np.array(r0["pads"][d]) / 1e3, np.array(r1["pads"][d]) / 1e3
            w0, w1 = cp0 + Rc0 @ l0, cp1 + Rc1 @ l1
            wr = hp1 + Rh1 @ (Rh0.T @ (w0 - hp0))
            da, dh = math.degrees(_wrap(az(w1) - az(w0))), math.degrees(_wrap(az(wr) - az(w0)))
            dig[d] = {"slide_deg": math.degrees(_wrap(math.atan2(l1[1], l1[0]) - math.atan2(l0[1], l0[0]))),
                      "world_deg": da, "hand_rigid_deg": dh, "in_hand_deg": da - dh,
                      "rho_mm": [1e3 * math.hypot(*l0[:2]), 1e3 * math.hypot(*l1[:2])], "z_mm": [1e3 * l0[2], 1e3 * l1[2]]}
        e = lambda r: {k: r["finger_q"][k] - v for k, v in r["finger_cmd"].items() if k in r["finger_q"]}
        e0, e1 = e(r0), e(r1)
        out.append({"run": run, "k": s["k"], "t": [r0["t"], r1["t"]], "wrist_meas_deg": s["wrist_meas_deg"],
                    "hand_deg": math.degrees(_wrap(_yaw_rel(Rh1, Rb1) - _yaw_rel(Rh0, Rb0))),
                    "cap_deg": math.degrees(_wrap(_yaw_rel(Rc1, Rb1) - _yaw_rel(Rc0, Rb0))),
                    "tip_N_mean": s["tip_N_mean"], "tip_N_min": s["tip_N_min"], "digits": dig,
                    "servo_err_change_deg": {k: math.degrees(e1[k] - e0[k]) for k in e0},
                    "cmd_change_deg": {k: math.degrees(r1["finger_cmd"][k] - r0["finger_cmd"][k]) for k in r0["finger_cmd"]}})
    return out


def run_decompose(runs=("r2_q_h60_10", "r2_k_noroll40", "r2_j_noroll80", "r2_h_L40_h60_depth80",
                        "r2_g_L40_h60_sat80", "r2_f_L40_h60_win", "r2_r_h45_10_L30")) -> dict:
    rows = []
    for r in runs:
        try:
            for x in decompose_run(r):
                rows.append(x)
                print(f"{r} #{x['k']}: hand {x['hand_deg']:.1f} cap {x['cap_deg']:.1f} | " + " ".join(
                    f"{d}: slide {v['slide_deg']:.1f} in-hand {v['in_hand_deg']:.1f}" for d, v in x["digits"].items()),
                    flush=True)
        except FileNotFoundError as e:
            print(r, "missing", e)
    return {"rows": rows}


# ---------------------------------------------------------------------------------------------------- thread catch
OUT_CATCH = ROOT / "results" / "objects" / "bottle_v3"
CATCH_VERSIONS = {"v2": {"neck_version": 2, "smooth_walls": True}, "v3": {"neck_version": 3, "smooth_walls": True}}


def catch_rest(extra: dict, off_mm: float, tilt_deg: float, secs: float = 5.0) -> dict:
    """A free cap placed 4 mm above the thread start at (offset, tilt), released at rest, left alone for secs."""
    import hoigenbench.validation.adl_derisk_thread as A
    from hoigenbench.validation.bottle_v2 import bottle_params
    with bottle_params(extra) as make_sim:
        rig = A.Rig(make_sim(engaged=False))
        rig.write_cap(np.array([off_mm / 1000, 0, rig.h_free + 0.004]), A.tilt_quat(tilt_deg))
        rig.sim.mj.mj_forward(rig.m, rig.d)
        caught, yaw = None, []
        for k in range(int(secs / rig.dt)):
            rig.sim.step(1)
            if caught is None and rig.hook.engaged:
                caught = (k + 1) * rig.dt
            if k % 250 == 0:
                yaw.append(rig.state()["yaw_deg"])
        st = rig.state()
    return {"offset_mm": off_mm, "tilt_deg": tilt_deg, "caught_s": caught, "end": {k: round(float(v), 3) for k, v in st.items()},
            "yaw_deg_every_0.5s": [round(y, 3) for y in yaw]}


def run_catch_rest() -> dict:
    out = {}
    for ver, extra in CATCH_VERSIONS.items():
        rows = [catch_rest(extra, o, t) for o in (0.0, 1.0, 2.0, 3.0, 3.5) for t in (0.0, 2.0, 4.0)]
        drift = [abs(r["yaw_deg_every_0.5s"][-1] - r["yaw_deg_every_0.5s"][1]) for r in rows if not r["caught_s"]]
        out[ver] = {"rows": rows, "caught": sum(r["caught_s"] is not None for r in rows), "n": len(rows),
                    "caught_at_s": [r["caught_s"] for r in rows if r["caught_s"]],
                    "uncaught_yaw_drift_deg_max": max(drift) if drift else None}
        print(ver, {k: v for k, v in out[ver].items() if k != "rows"}, flush=True)
    return out


def run_catch_press() -> dict:
    import hoigenbench.validation.adl_derisk_thread as A
    import hoigenbench.validation.bottle_v2 as B
    from hoigenbench.validation.bottle_v2 import bottle_params
    B.VERSIONS = dict(CATCH_VERSIONS)
    out = {"press": B.run_press(), "unpressed": {}}
    for ver, extra in CATCH_VERSIONS.items():
        rows = []
        with bottle_params(extra) as make_sim:
            for off, tilt in ((0, 0), (1, 0), (3, 0), (2, 5)):
                for push in (0.0, 0.1):
                    rig = A.Rig(make_sim(engaged=False))
                    A.set_down(rig, off, tilt)
                    r = B.press_twist(rig, push, deg=45.0)
                    rows.append({"start": [off, tilt], "push_N": push, "caught_deg": r["caught_deg"], "end": r["end"]})
                    print(ver, "unpressed", off, tilt, push, r["caught_deg"], flush=True)
        out["unpressed"][ver] = rows
    return out


def run_catch_feel() -> dict:
    import hoigenbench.validation.bottle_v2 as B
    B.VERSIONS = dict(CATCH_VERSIONS)
    return B.run_feel()


def run_catch_a1() -> dict:
    import hoigenbench.validation.bottle_v2 as B
    B.VERSIONS = dict(CATCH_VERSIONS)
    return B.run_a1()


def run_catch_env() -> dict:
    """bottle_v2's real-Env cross-check (drink_water, idle SMPL-X v3 body, no water, the cap starting free) with neck
    v3: set-down + 0.3 N twist, 1 N press-twist, and the no-glue audit; plus the set-down cap left alone 3 s."""
    import mujoco
    import hoigenbench.validation.adl_derisk_thread as A
    import hoigenbench.validation.bottle_v2 as B
    B.VERSIONS = {"v2": dict(CATCH_VERSIONS["v3"])}          # run_env reads VERSIONS["v2"]
    out = B.run_env()
    # the rest test on the same kind of Env
    import copy
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    objs = copy.deepcopy(task.spec["scene"]["objects"])
    for o in objs:
        o["params"] = {**o.get("params", {}), **({"engaged": False, **CATCH_VERSIONS["v3"]}
                                                 if o["type"] == "threaded_bottle" else {"smooth_walls": True})}
    env = Env(task, overrides=no_water_overrides(task, {"scene": {"objects": objs}}))
    es = A.EnvSim.__new__(A.EnvSim)
    es.env, es.mj, es.model, es.data, es.hooks = env, mujoco, env.model, env.data, env.hooks
    rest = []
    for off, tilt in ((0, 0), (2, 0), (3, 4), (3.5, 2)):
        env.reset()
        rig = A.Rig(es)
        es.step(50)
        st = A.set_down(rig, off, tilt)
        y0 = rig.state()["yaw_deg"]
        es.step(1500)
        s1 = rig.state()
        rest.append({"start": [off, tilt], "settled": {k: _r(st[k], 3) for k in ("offset_mm", "tilt_deg", "dh_mm")},
                     "engaged_after_3s": bool(s1["engaged"]), "yaw_drift_deg": round(s1["yaw_deg"] - y0, 4)})
        print("ENV rest", rest[-1], flush=True)
    out["rest"] = rest
    return out


def _r(x, n=2):
    return None if x is None else round(float(x), n)


# ---------------------------------------------------------------------------------------------------- main

def _save(name: str, data, out: Path = OUT) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{name}.json"
    f.write_text(json.dumps(data, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))
    return f


def main(argv) -> int:
    what = argv[1:] or ["capacity"]
    for w in what:
        t0 = time.time()
        data = {"capacity": run_capacity, "strokes": run_strokes, "replay": run_replay,
                "decompose": run_decompose, "thread": run_thread, "catch_rest": run_catch_rest,
                "catch_press": run_catch_press, "catch_feel": run_catch_feel, "catch_a1": run_catch_a1,
                "catch_env": run_catch_env}[w]()
        data["wall_s"] = round(time.time() - t0, 1)
        print("wrote", _save(w, data, OUT_CATCH if w.startswith("catch") else OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
