"""Evidence for threaded_bottle `neck_version: 2` and `smooth_walls` (object-physics agent, 2026-11-13). RIGS, not
solutions: what moves the cap is a scripted stand-in for a hand, as in hoigenbench/validation/adl_derisk_thread.py,
whose rigs this module re-runs on both versions (same harness: the drink_water bottle, no water = fill_as_mass, the
task's solver options incl. noslip 10, dt 2 ms unless stated).

  a1     set a free cap down at (offset 0-5 mm, tilt 0-15 deg), let go, settle; then a kinematic CW spin and an xfrc
         twist with a 0.3 / 1 N push (A1.1-2)
  feel   a held cap (xfrc impedance: lateral K, capped push, the start tilt held) lowered at 2 cm/s while turning CW at
         0.5 rad/s from (offset, tilt) (A1.3)
  press  the cap resting on the thread start, twisted CW with a 0.3-10 N push: catch, lowest h before the catch (jam)
  creep  three force-controlled sphere pads turning the engaged cap (A2), with the pad carrier gravity-compensated:
         A2's 10 kg carrier hung its weight on the pads' friction inside each step (the "creep")
  env    the real Env (drink_water, SMPL-X v3 body idle) with the options on: A1 cases, the 1 N press, the audit
  tap    hoigenbench.validation.impacts' fingertip tap on the cup / bottle wall with smooth_walls (the impacts rig)

Run:  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.bottle_v2 a1|feel|press|creep|env|tap
Out:  results/objects/bottle_v2/*.json
"""
from __future__ import annotations

import contextlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import hoigenbench.validation.adl_derisk_thread as A
from hoigenbench.sim.objects._geom import quat_mul, quat_z, twist_angle_z, wrap_pi
from hoigenbench.sim.objects._standalone import Gripper, build_parts

OUT = Path(__file__).resolve().parents[2] / "results" / "objects" / "bottle_v2"
VERSIONS = {"v1": {}, "v2": {"neck_version": 2, "smooth_walls": True}}


@contextlib.contextmanager
def bottle_params(extra: dict, option: str | None = None):
    """adl_derisk_thread's rigs with extra bottle params (and optionally other solver options)."""
    old_make, old_opt = A.make_sim, A.OPTION

    def make_sim(engaged, grippers=(), extra_world="", actuator=""):
        params = {**A.task_bottle_params(), "fill_as_mass": True, "engaged": bool(engaged), **extra}
        parts = build_parts([("threaded_bottle", "bottle", params, A.BOTTLE_XYZ, None)])
        return A.PadSim(parts, grippers=list(grippers), option=A.OPTION, extra_world=extra_world, actuator=actuator)
    A.make_sim = make_sim
    if option is not None:
        A.OPTION = option
    try:
        yield make_sim
    finally:
        A.make_sim, A.OPTION = old_make, old_opt


def _r(x, n=2):
    return None if x is None else round(float(x), n)


# ---- A1: set down, spin, twist -----------------------------------------------------------------------------------

def run_a1(offsets=(0, 1, 2, 3, 4, 5), tilts=(0, 5, 10, 15)) -> dict:
    out = {}
    for ver, extra in VERSIONS.items():
        rows = []
        with bottle_params(extra) as make_sim:
            for off in offsets:
                for tilt in tilts:
                    rig = A.Rig(make_sim(engaged=False))
                    st = A.set_down(rig, off, tilt)
                    snap = (rig.d.qpos.copy(), rig.d.qvel.copy(), rig.d.time, rig.hook.get_state(rig.m, rig.d))
                    row = {"offset_mm": off, "tilt_deg": tilt, "touch": st["touch"],
                           "settled": {k: _r(st[k]) for k in ("offset_mm", "tilt_deg", "dh_mm")},
                           "in_window": bool(st["in_window"]), "spin_kinematic_caught_deg": None}
                    row["spin_kinematic_caught_deg"] = _r(A.spin_kinematic(rig)["caught_at_deg"], 1)
                    for push in (0.3, 1.0):
                        rig.d.qpos[:], rig.d.qvel[:], rig.d.time = snap[0], snap[1], snap[2]
                        rig.hook.set_state(rig.m, rig.d, snap[3])
                        rig.sim.mj.mj_forward(rig.m, rig.d)
                        r = A.impedance_turn(rig, push_N=push)
                        # jam: not caught, the cap sunk below the thread start while still on the neck
                        row[f"twist_{push}N"] = {"caught_deg": _r(r["caught_at_deg"], 1), "end_dh_mm": _r(r["end"]["dh_mm"]),
                                                 "jam": bool(r["caught_at_deg"] is None and -8.0 < r["end"]["dh_mm"] < -0.8
                                                             and r["end"]["offset_mm"] < 3.0)}
                    rows.append(row)
        n = len(rows)
        out[ver] = {"rows": rows, "summary": {
            "settled_in_window": sum(r["in_window"] for r in rows), "n": n,
            "fell_off": sum(r["settled"]["offset_mm"] > 10 for r in rows),
            "caught_kinematic_spin": sum(r["spin_kinematic_caught_deg"] is not None for r in rows),
            "caught_twist_0.3N": sum(r["twist_0.3N"]["caught_deg"] is not None for r in rows),
            "caught_twist_1N": sum(r["twist_1.0N"]["caught_deg"] is not None for r in rows),
            "jams_0.3N": sum(r["twist_0.3N"]["jam"] for r in rows), "jams_1N": sum(r["twist_1.0N"]["jam"] for r in rows)}}
        print(ver, out[ver]["summary"], flush=True)
    return out


# ---- A1.3: held cap lowered while turning ------------------------------------------------------------------------

def run_feel(offsets=(0, 1, 2, 3, 4, 5), tilts=(0, 5, 10, 15),
             holds=((100.0, 0.3), (100.0, 1.0), (100.0, 2.0), (20.0, 0.3))) -> dict:
    out = {}
    for ver, extra in VERSIONS.items():
        out[ver] = []
        with bottle_params(extra):
            for K, push in holds:
                grid = {}
                for off in offsets:
                    for tilt in tilts:
                        r = A.feel_for_thread(off_mm=off, tilt_deg=tilt, K_lat=K, push_N=push)
                        e = r["end"]
                        grid[f"{off},{tilt}"] = {"caught_t": _r(r["caught"] and r["caught"]["t"]),
                                                 "end_dh_mm": _r(e["dh_mm"]), "end_tilt": _r(e["tilt_deg"], 1),
                                                 "engaged": bool(e["engaged"]),
                                                 "seated": bool(e["engaged"] and abs(e["dh_mm"] + 3.47) < 0.3)}
                n_c = sum(v["caught_t"] is not None for v in grid.values())
                out[ver].append({"K_lat": K, "push_N": push, "caught": n_c, "n": len(grid), "grid": grid,
                                 "map": " | ".join(f"{o}mm " + "".join(
                                     ("S" if grid[f"{o},{t}"]["seated"] else "c" if grid[f"{o},{t}"]["caught_t"] is not None
                                      else ".") for t in tilts) for o in offsets)})
                print(ver, K, push, out[ver][-1]["caught"], out[ver][-1]["map"], flush=True)
    return out


# ---- press while turning -----------------------------------------------------------------------------------------

def press_twist(rig, push: float, deg: float = 30.0, timeout: float = 1.5) -> dict:
    """impedance_turn with the lowest cap height before the catch recorded."""
    m, d = rig.m, rig.d
    _, q = rig.cap_rel()
    last = twist_angle_z(q)
    turned, caught, lo, t0 = 0.0, None, 1e9, d.time
    while d.time - t0 < timeout and turned < math.radians(deg):
        axis = d.xmat[rig.b_bot].reshape(3, 3)[:, 2]
        eng = bool(rig.hook.engaged)
        I_eff = 1.0e-5 + (3.3e-4 if eng else 0.0)
        k = (0.15 if eng else 0.5) * I_eff / rig.dt
        ff = -rig.hook.tau_run if eng else -1.4 * 0.6 * (push + 0.03) * 0.0145
        tau = float(np.clip(k * (-1.0 - rig.omega_rel()) + ff, -0.05, 0.05))
        rig.sim.step(1, xfrc={("cap_engaged" if eng else "cap"): np.r_[-push * axis, tau * axis]})
        _, q = rig.cap_rel()
        y = twist_angle_z(q)
        turned -= wrap_pi(y - last)
        last = y
        if caught is None:
            lo = min(lo, rig.state()["dh_mm"])
            if rig.hook.engaged:
                caught = math.degrees(turned)
    return {"caught_deg": _r(caught, 1), "min_dh_before_catch_mm": _r(lo), "end": {k: _r(v) for k, v in rig.state().items()}}


def run_press(pushes=(0.3, 1.0, 2.0, 3.0, 5.0, 10.0), starts=((0, 0), (3, 0), (2, 10))) -> dict:
    out = {}
    for ver, extra in VERSIONS.items():
        out[ver] = []
        with bottle_params(extra) as make_sim:
            for off, tilt in starts:
                for push in pushes:
                    rig = A.Rig(make_sim(engaged=False))
                    st = A.set_down(rig, off, tilt)
                    r = press_twist(rig, push)
                    r.update({"start": [off, tilt], "push_N": push, "settled_dh_mm": _r(st["dh_mm"]),
                              "jam": bool(r["caught_deg"] is None and r["min_dh_before_catch_mm"] < -0.8)})
                    out[ver].append(r)
                    print(ver, off, tilt, push, r["caught_deg"], r["min_dh_before_catch_mm"], "JAM" if r["jam"] else "", flush=True)
    return out


# ---- A2 with the pad carrier gravity-compensated -----------------------------------------------------------------

def run_creep_one(Fn: float, extra: dict, rot_deg=60.0, rot_s=0.5, phi0_deg=60.0, gravcomp=True, dt=0.002) -> float:
    """One 60 deg stroke of A2's three pads (constant force Fn each) on the engaged cap starting at phi0 (0 = at the
    seat: breakaway; 60 = running). Returns the slip in % of the pad rotation."""
    from hoigenbench.sim.objects.bottle import bottle_dims
    opt = A.OPTION.replace('timestep="0.002"', f'timestep="{dt:g}"')
    d0 = bottle_dims({**A.task_bottle_params(), "fill_as_mass": True, **extra})
    z_mid = A.BOTTLE_XYZ[2] + d0["h_seat"] + 0.5 * d0["cap_h"]
    world, acts = A.pad_xml(d0["R_cap"], z_mid, A.BOTTLE_XYZ[:2])
    if gravcomp:
        world = world.replace('<body name="padbase" ', '<body name="padbase" gravcomp="1" ')
        for i in range(3):
            world = world.replace(f'<body name="pad{i}" ', f'<body name="pad{i}" gravcomp="1" ')
    with bottle_params(extra, option=opt) as make_sim:
        sim = make_sim(engaged=True, grippers=[Gripper("gb", "bottle", True)], extra_world=world, actuator=acts)
    rig = A.Rig(sim)
    m, d, hook = rig.m, rig.d, rig.hook
    if phi0_deg:
        phi0 = math.radians(phi0_deg)
        d.qpos[hook.qh], d.qpos[hook.qs] = phi0, hook.k * phi0
        rig.write_cap(np.array([0, 0, hook.h_seat + hook.k * phi0]), quat_z(phi0))
        sim.mj.mj_forward(m, d)
    car = m.body("carrier").mocapid[0]
    jpb = m.body_jntadr[m.body("padbase").id]
    qpb, vpb = m.jnt_qposadr[jpb], m.jnt_dofadr[jpb]
    q0, p0 = d.mocap_quat[car].copy(), d.mocap_pos[car].copy()

    def step(ang, w, F):
        d.qpos[qpb:qpb + 3] = p0
        d.qpos[qpb + 3:qpb + 7] = quat_mul(quat_z(ang), q0)
        d.qvel[vpb:vpb + 6] = 0.0
        d.qvel[vpb + 5] = w
        d.ctrl[:] = F
        sim.step(1)
    for k in range(int(0.2 / rig.dt)):
        step(0.0, 0.0, np.zeros(3))
    for k in range(int(0.4 / rig.dt)):
        step(0.0, 0.0, np.full(3, Fn * min(1.0, k / (0.2 / rig.dt))))
    ph0 = float(d.qpos[hook.qh])
    nst = int(round(rot_s / rig.dt))
    for k in range(nst):
        step(math.radians(rot_deg) * (k + 1) / nst, math.radians(rot_deg) / rot_s, np.full(3, Fn))
    return 100.0 * (1.0 - math.degrees(float(d.qpos[hook.qh]) - ph0) / rot_deg)


def run_creep(forces=(1.5, 2.0, 2.5, 3.0, 4.0, 8.0, 15.0)) -> dict:
    cases = [("A2 as run (no gravcomp), running", dict(gravcomp=False)),
             ("gravcomp, running (phi0 60 deg)", {}),
             ("gravcomp, breakaway (from the seat)", dict(phi0_deg=0.0)),
             ("gravcomp, running, 60 deg in 2 s", dict(rot_s=2.0)),
             ("gravcomp, running, 60 deg in 0.25 s", dict(rot_s=0.25)),
             ("gravcomp, running, dt 1 ms", dict(dt=0.001)),
             ("gravcomp, breakaway, dt 1 ms", dict(dt=0.001, phi0_deg=0.0))]
    out = {"forces_N_per_pad": list(forces), "rows": []}
    for ver, extra in VERSIONS.items():
        for label, kw in cases:
            slips = [_r(run_creep_one(F, extra, **kw), 1) for F in forces]
            out["rows"].append({"version": ver, "case": label, "slip_pct": slips})
            print(ver, label, slips, flush=True)
    return out


# ---- the real Env ------------------------------------------------------------------------------------------------

def run_env(cases=((0, 0), (3, 0), (2, 10), (4, 5))) -> dict:
    """A1 set-down + 0.3 N twist and a 1 N press-twist in the real Env (drink_water with the options on, the cap
    starting free on the thread start), and the no-glue audit of that compiled model."""
    import copy
    import mujoco
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    objs = copy.deepcopy(task.spec["scene"]["objects"])
    for o in objs:
        o["params"] = {**o.get("params", {}), **({"engaged": False, **VERSIONS["v2"]} if o["type"] == "threaded_bottle"
                                                 else {"smooth_walls": True})}
    t0 = time.time()
    env = Env(task, overrides=no_water_overrides(task, {"scene": {"objects": objs}}))
    env.reset()
    es = A.EnvSim.__new__(A.EnvSim)
    es.env, es.mj, es.model, es.data, es.hooks = env, mujoco, env.model, env.data, env.hooks
    out = {"build_s": round(time.time() - t0, 1), "cases": []}
    try:
        from hoigenbench.skills.audit import audit_run
        rep = audit_run(env.model, env=env, info=getattr(env, "info", None))
        mine = [it for it in rep["items"] if any(s in it["name"] for s in ("neckproxy", "threadproxy", "body_0", "hull",
                                                                          "core_0", "_lip_", "skirtch"))]
        out["audit"] = {"ok": rep["ok"], "violations": rep["violations"], "items_of_these_options": mine,
                        "counts": {str(k): v for k, v in rep["counts"].items()}}
    except Exception as e:                       # noqa: BLE001
        out["audit"] = {"error": f"{type(e).__name__}: {e}"}
    for off, tilt in cases:
        env.reset()
        rig = A.Rig(es)
        for _ in range(50):
            es.step(1)
        st = A.set_down(rig, off, tilt)
        snap = (rig.d.qpos.copy(), rig.d.qvel.copy(), rig.d.time, rig.hook.get_state(rig.m, rig.d))
        imp = A.impedance_turn(rig, push_N=0.3)
        rig.d.qpos[:], rig.d.qvel[:], rig.d.time = snap[0], snap[1], snap[2]
        rig.hook.set_state(rig.m, rig.d, snap[3])
        mujoco.mj_forward(rig.m, rig.d)
        pr = press_twist(rig, 1.0)
        row = {"start": [off, tilt], "settled": {k: _r(st[k]) for k in ("offset_mm", "tilt_deg", "dh_mm")},
               "in_window": bool(st["in_window"]), "twist_0.3N_caught_deg": _r(imp["caught_at_deg"], 1),
               "press_1N": pr}
        out["cases"].append(row)
        print("ENV", row, flush=True)
    return out


# ---- fingertip tap (impacts agent's rig) -------------------------------------------------------------------------

def run_tap(surface: str, mode: str = "smooth", dts=(0.002, 0.0002)) -> dict:
    import hoigenbench.validation.functional as F
    import hoigenbench.validation.impacts as I
    params = {"smooth": {"smooth_walls": True}, "base": {}}[mode]
    orig = F.overrides_for

    def ov(*a, **k):
        o = orig(*a, **k)
        for obj in o.get("scene", {}).get("objects", []):
            obj["params"] = {**(obj.get("params") or {}), **params}
        return o
    F.overrides_for = ov
    I.write = lambda name, res: (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=I._json_default))
    yaws = {"cup": (0, 2, 4, 6, 8, 10, 12, 14, 16), "bottle": (0, 4, 8, 12, 16, 20)}[surface]
    try:
        r = I.sweep_taps(surface, v0s=(0.5,), dts=dts, variants=("base",), yaws=tuple(float(y) for y in yaws),
                         tag=f"_{mode}")
    finally:
        F.overrides_for = orig
    out = {}
    for dt in dts:
        pk = [x["peak_raw_N"] for x in r["runs"] if abs(x["dt_ms"] - dt * 1e3) < 1e-9 and "peak_raw_N" in x]
        out[f"{dt * 1e3:g} ms"] = {"median_N": _r(statistics.median(pk), 1), "worst_N": _r(max(pk), 1), "n": len(pk),
                                   "peaks_N": [_r(x, 1) for x in pk]}
    print(surface, mode, out, flush=True)
    return out


def main(argv) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    what = argv[1] if len(argv) > 1 else "a1"
    t0 = time.time()
    if what == "a1":
        res = run_a1()
    elif what == "feel":
        res = run_feel()
    elif what == "press":
        res = run_press()
    elif what == "creep":
        res = run_creep()
    elif what == "env":
        res = run_env()
    elif what == "tap":
        res = {s: run_tap(s) for s in (argv[2:] or ["cup", "bottle"])}
        what = "tap_summary"
    else:
        raise SystemExit(__doc__)
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"), "wall_s": round(time.time() - t0, 1), **res}
    (OUT / f"{what}.json").write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
