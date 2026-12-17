"""`hgb view`: the live, interactive MuJoCo viewer (keys and controls: hoigenbench.viz.VIEW_HELP).

    .venv/bin/hgb view                                   # SMPL-X neutral, preset v3; fist first; arrows cycle
    .venv/bin/hgb view --subject clinicians/v2/c000 --preset v2      # the SOMA-X subject on body v2
    .venv/bin/hgb view --scenario cylinder_hold --body colliders=capsule,contact=v3
    .venv/bin/hgb view --headless --all --seconds 2      # no window: step every scenario, print the HUD

The physics runs in this thread with hoigenbench.viz.world.World (the env's physics_step, real PD actuators,
60 Hz control ticks) paced to the wall clock; the viewer (mujoco.viewer.launch_passive) renders and applies mouse
perturbations (ctrl + drag) through data.xfrc_applied at every sync. Key presses arrive on the viewer's thread and
are queued for the physics loop, so the model and data are only changed here.
"""
from __future__ import annotations

import sys
import time
from typing import Any

import numpy as np

from . import FALLBACK_SUBJECT, SCENARIO_NAMES, VIEW_HELP, parse_body_args, parse_subject, subject_label

KEY_SPACE, KEY_BACKSPACE, KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 32, 259, 262, 263, 264, 265
CONTACT_WIDTH, CONTACT_HEIGHT, FORCE_WIDTH = 0.06, 0.02, 0.03      # x model.stat.meansize (~7.9 cm): 4.7 / 1.6 / 2.4 mm
MAX_TICKS_PER_FRAME = 8                                             # slower than real time: fall behind, don't spiral
FRAME_S = 1.0 / 60.0


def make_world(body: dict, subject: dict | None, table: bool = False, log=None) -> Any:
    """World on `subject`; an SMPL-X subject that cannot be built (no model files, no generated outputs:
    FileNotFoundError from hoigenbench.sim.smplx_body) falls back to the vendored SOMA-X subject with a one-line note."""
    from ..sim import smplx_body
    from .world import World
    try:
        return World(body=body, table=table, subject=subject)
    except FileNotFoundError as e:
        if not (subject and smplx_body.is_smplx(subject)):
            raise
        msg = (f"[hgb view] note: SMPL-X subject {subject_label(subject)} unavailable "
               f"({(str(e).splitlines() or [''])[0][:160]}); showing the vendored SOMA-X subject "
               f"{subject_label(FALLBACK_SUBJECT)} instead")
        (log or (lambda x: print(x, flush=True)))(msg)
        return World(body=body, table=table, subject=dict(FALLBACK_SUBJECT))


def _world(a) -> Any:
    body = parse_body_args(a.body, getattr(a, "preset", None))
    subject = parse_subject(getattr(a, "subject", None))
    t0 = time.perf_counter()
    w = make_world(body, subject, table=a.table)
    opts = ", ".join(f"{k}={v}" for k, v in w.body_options.items())
    print(f"[hgb view] subject: {subject_label(w.subject)} | body: {opts} | self-penetration pairs: "
          f"{len(w.metrics.pairs.g1)} ({w.metrics.pairs.source}) | built in {time.perf_counter() - t0:.1f} s",
          flush=True)
    return w


def _setups(w, names) -> dict:
    from .scenarios import build_setup
    out = {}
    for n in names:
        s = build_setup(w, n)
        if s.plan.missing:
            print(f"[hgb view] {n}: this body has no {sorted(s.plan.missing)}; those targets are skipped", flush=True)
        out[n] = s
    return out


def headless(a) -> int:
    """Step the scenario(s) without a window and print the HUD; returns a process exit code."""
    from .world import run_headless
    names = list(SCENARIO_NAMES) if a.all else [a.scenario]
    w = _world(a)
    worst = {}
    for n in names:
        s = _setups(w, [n])[n]
        print(f"--- {n}: {s.duration:.1f} s scenario, running {a.seconds or s.duration:.1f} s", flush=True)
        r = run_headless(w, s, seconds=a.seconds, name=n, hud=lambda line: print(line, flush=True))
        worst[n] = r
    print("--- worst per scenario, each from its own run (sampled every 0.1 s; scenarios that start with the same "
          "motion, e.g. fist and thumb_across, share their early worst values)")
    for n, r in worst.items():
        ex = ", ".join(f"{k} {v:.2f}" for k, v in r["extra"].items() if isinstance(v, float))
        wh = r.get("where", {})
        print(f"{n:14s} pen {r['pen_checked']:5.2f} mm ({wh.get('pen_checked', '-')}) | excl +{r['pen_excl_growth']:5.2f} "
              f"mm ({wh.get('pen_excl_growth', '-')}) | limit {r['limit_excess']:5.2f} deg "
              f"({wh.get('limit_excess', '-')}) | contacts <= {r['ncon_max']}"
              f" | {r['t']:.1f} s sim in {r['wall_s']:.1f} s" + (f" | {ex}" if ex else ""))
    return 0


def _hud_texts(name: str, title: str, t: float, dur: float, phase: str, mt: dict, extra: dict, rtf: float,
               paused: bool, force_mult: float) -> tuple[str, str]:
    left = ["scenario", "time", "phase", "self-pen (checked)", "excluded pairs", "joint limit", "contacts"]
    right = [f"{name}: {title}" + ("   [PAUSED]" if paused else ""),
             f"{t:5.2f} / {dur:.1f} s   (x{rtf:.2f} real time)",
             phase or "-",
             f"{mt['pen_checked']:.2f} mm" + (f"  {mt['pen_checked_pair']}" if mt.get("pen_checked_pair") else ""),
             f"+{mt['pen_excl_growth']:.2f} mm since start" + (f"  {mt['pen_excl_growth_pair']}"
                                                              if mt.get("pen_excl_growth_pair") else ""),
             f"{mt['limit_excess']:.2f} deg past" + (f"  {mt['limit_joint']}" if mt.get("limit_joint") else ""),
             f"{mt['ncon']} (self {mt['ncon_self']}, external {mt['ncon_ext']})"]
    for k, v in extra.items():
        if isinstance(v, float):
            left.append(k)
            right.append(f"{v:.2f}")
    left.append("keys")
    right.append(f"space pause | <- -> scenario | 1-8 jump | bksp restart | up/down force x{force_mult:g} | V camera")
    return "\n".join(left), "\n".join(right)


def live(a) -> int:
    import mujoco
    import mujoco.viewer

    from .scenarios import SCENARIOS
    from .world import CONTROL_HZ, hud_line

    if a.scenario not in SCENARIO_NAMES:
        print(f"unknown scenario {a.scenario!r}; choose from {', '.join(SCENARIO_NAMES)}", file=sys.stderr)
        return 2
    w = _world(a)
    m, d = w.model, w.data
    names = list(SCENARIO_NAMES)
    setups: dict = {}
    st = {"paused": False, "goto": None, "restart": False, "force_mult": 1.0, "cam": None, "vis": True}

    def key_callback(key: int) -> None:          # viewer thread: only queue requests
        if key == KEY_SPACE:
            st["paused"] = not st["paused"]
        elif key == KEY_RIGHT:
            st["goto"] = "+1"
        elif key == KEY_LEFT:
            st["goto"] = "-1"
        elif ord("1") <= key <= ord("8"):
            st["goto"] = names[key - ord("1")]
        elif key == KEY_BACKSPACE:
            st["restart"] = True
        elif key == KEY_UP:
            st["force_mult"] = min(st["force_mult"] * 2.0, 64.0)
            st["vis"] = True
        elif key == KEY_DOWN:
            st["force_mult"] = max(st["force_mult"] / 2.0, 1.0 / 64.0)
            st["vis"] = True
        elif key == ord("V"):
            st["cam"] = "toggle"

    cur = {"name": a.scenario, "setup": None, "focus_hand": True}

    def setup_for(n: str):
        if n not in setups:
            setups.update(_setups(w, [n]))
        return setups[n]

    def apply_vis(v) -> None:
        s = cur["setup"]
        m.vis.map.force = float(s.force_scale * st["force_mult"] * m.stat.meanmass)
        m.vis.scale.contactwidth, m.vis.scale.contactheight = CONTACT_WIDTH, CONTACT_HEIGHT
        m.vis.scale.forcewidth = FORCE_WIDTH
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1

    def aim(v, body_cam: bool = False) -> None:
        c = dict(cur["setup"].camera)
        if body_cam:
            c = {"focus": "Chest", "distance": 2.1, "azimuth": -60.0, "elevation": -12.0}
        v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        v.cam.lookat[:] = w.body_pos(c.get("focus", "Chest"))
        v.cam.distance = float(c.get("distance", 1.5))
        v.cam.azimuth = float(c.get("azimuth", -60.0))
        v.cam.elevation = float(c.get("elevation", -12.0))

    def start(v, n: str) -> None:
        s = setup_for(n)
        cur.update(name=n, setup=s)
        with v.lock():
            w.start(s)
            apply_vis(v)
            aim(v)
            cur["focus_hand"] = s.camera.get("focus", "") not in ("Chest",)
        sc = SCENARIOS[n]
        print(f"\n=== {names.index(n) + 1}. {n}: {sc.title} ({s.duration:.1f} s) - {sc.demonstrates}\n    accurate: "
              f"{sc.accurate}", flush=True)

    print("[hgb view] opening the viewer (keys: hgb view --help)", flush=True)
    with mujoco.viewer.launch_passive(m, d, key_callback=key_callback) as v:
        start(v, cur["name"])
        wall0, sim0 = time.perf_counter(), w.t
        next_hud = 1.0
        last_mt: dict | None = None
        last_extra: dict = {}
        t_metric = -1.0
        rtf_wall, rtf_sim = time.perf_counter(), w.t
        rtf = 1.0
        while v.is_running():
            f0 = time.perf_counter()
            goto, st["goto"] = st["goto"], None
            if goto is not None or st["restart"]:
                st["restart"] = False
                n = cur["name"]
                if goto in ("+1", "-1"):
                    n = names[(names.index(n) + (1 if goto == "+1" else -1)) % len(names)]
                elif goto:
                    n = goto
                start(v, n)
                wall0, sim0, next_hud, t_metric = time.perf_counter(), w.t, 1.0, -1.0
            if st["vis"]:
                st["vis"] = False
                with v.lock():
                    apply_vis(v)
            if st["cam"] is not None:
                st["cam"] = None
                cur["focus_hand"] = not cur["focus_hand"]
                with v.lock():
                    aim(v, body_cam=not cur["focus_hand"])
            if st["paused"]:
                wall0, sim0 = time.perf_counter(), w.t        # resume where we are, no catch-up burst
            else:
                due = sim0 + (time.perf_counter() - wall0) * a.speed
                k = 0
                try:
                    while w.t + 1e-9 < due and k < MAX_TICKS_PER_FRAME:
                        w.tick()
                        k += 1
                except FloatingPointError as e:
                    print(f"[hgb view] {e}; restarting the scenario", flush=True)
                    st["restart"] = True
                if w.t + 0.25 < due:                         # slower than real time: re-anchor
                    wall0, sim0 = time.perf_counter(), w.t
                if w.t >= cur["setup"].duration:
                    st["goto"] = None if a.loop else "+1"
                    st["restart"] = bool(a.loop)
            if w.t - t_metric >= 0.1 or last_mt is None:
                t_metric = w.t
                last_mt, last_extra = w.metrics(), w.extra()
                now = time.perf_counter()
                if now - rtf_wall > 0.5:
                    rtf = (w.t - rtf_sim) / (now - rtf_wall) if w.t >= rtf_sim else rtf
                    rtf_wall, rtf_sim = now, w.t
                try:
                    l, r = _hud_texts(cur["name"], SCENARIOS[cur["name"]].title, w.t, cur["setup"].duration,
                                      cur["setup"].plan.phase(w.t), last_mt, last_extra, rtf, st["paused"],
                                      st["force_mult"])
                    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, l, r))
                except Exception:
                    pass                                     # older viewers without overlay text: terminal only
            if w.t >= next_hud:
                next_hud = np.floor(w.t) + 1.0
                print(hud_line(w.t, cur["name"], last_mt, last_extra, rtf=rtf), flush=True)
            v.sync()
            time.sleep(max(0.0, FRAME_S - (time.perf_counter() - f0)))
    return 0


def main_from_args(a) -> int:
    try:
        return headless(a) if a.headless else live(a)
    except ValueError as e:                        # e.g. a body option value not implemented yet
        print(f"[hgb view] {e}", file=sys.stderr)
        return 2


def main(argv=None) -> int:
    import argparse

    from . import add_view_args
    p = argparse.ArgumentParser(prog="hgb view", description=VIEW_HELP,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_view_args(p)
    return main_from_args(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
