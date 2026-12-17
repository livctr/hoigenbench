"""Arm tracking rig: does the hand follow the planned wrist path, and if not, where is it lost?

    .venv/bin/python -m hoigenbench.validation.arm_tracking run --object drinking_glass --seeds 101-104 --run base
    .venv/bin/python -m hoigenbench.validation.arm_tracking summary results/arm_tracking/base

One grasp-bench trial (hoigenbench.grasp.bench.run_trial: the seated SMPL-X body, preset v3, the catalog object on the
table, the family's GraspSteps + the bench protocol) with a per-tick recorder on the policy side. The recorder reads the
policy's own state (its ArmDriver: planned track, command, IK solution, joint targets) and the observation, and does
forward kinematics on its OWN copy of the policy's private model (kin.Kin), so the run is not perturbed (the policy's
model and command are only read). Every tick of the controlled arm it decomposes the hand's position error against the
plan into the stages of the arm controller:

    p_plan   ArmDriver.desired_wrist(t) + seek + press        (the plan, without the homing integral)
    p_cmd    ArmDriver.wrist_cmd                                (+ the homing / object integral: e_int = p_cmd - p_plan)
    p_ik     FK of this tick's IK solution                      (e_ik = p_ik - p_cmd: the per-tick IK residual)
    p_tgt    FK of the joint targets sent (body at its measured root)   (e_filt = p_tgt - p_ik: the target filter)
    p_B      FK with the arm joints at their targets and the trunk as measured (e_trunk = p_B - p_tgt)
    p_meas   the measured hand link                             (e_arm = p_meas - p_B: the arm joints' servo error)

so p_meas - p_plan = e_int + e_ik + e_filt + e_trunk + e_arm exactly. The error is also split along / across the
planned velocity direction (lag vs a swing off the path). Per tick it also keeps the arm and trunk joints (measured,
targets, IK output), the hand's contact forces by segment, the target object's pose, the reach goal and phase.

Phases summarised (summary()): "final15" = ticks of the reach / grasp seek before the first hand-object contact with
the PLANNED wrist within 15 cm of the reach goal; "approach" = the straight final approach (t >= Reach.t_app) before
contact; "hold" = object mode while the hand holds (lift / hold / shake / place). Thresholds are chosen (stated).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "arm_tracking"


def _quat_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _ang_deg(Ra, Rb) -> float:
    c = max(-1.0, min(1.0, 0.5 * (float(np.trace(np.asarray(Ra) @ np.asarray(Rb).T)) - 1.0)))
    return math.degrees(math.acos(c))


class Recorder:
    """Per-tick recorder (policy side + its own Kin). Call rec(pol, obs, action) after the policy acted."""

    def __init__(self, info: dict, side: str, obj: str | None = None, probe_every: int = 0):
        from hoigenbench.skills.kin import TRUNK, Kin, arm_joints
        self.probe_every = int(probe_every)   # > 0: every k ticks of a reach before contact, a plan-time IK solve
                                              # (150 iterations; warm, and with restarts) of this tick's commanded goal
        self.kin = Kin(info)
        self.side, self.obj = side, obj
        self.names = list(info["actuator_names"])
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.arm = [n for n in arm_joints(side) if n in self.idx]
        self.trunk = [n for n in TRUNK if n in self.idx]
        self.joints = self.arm + self.trunk
        self.link = ("Right" if side == "R" else "Left") + "Hand"
        self.li = list(info["link_names"]).index(self.link)
        self.links = list(info["link_names"])
        self.body = set(self.links)
        self.rows: list[dict] = []
        self.goal = None              # the current reach's goal (kept until the next reach)
        self.reach_id = 0
        self._last_owner = None

    def _wrist(self):
        w = self.kin.wrist(self.side)
        return np.asarray(w.p, float).copy(), np.asarray(w.R, float).copy()

    def _forces(self, obs) -> dict:
        pre = self.link
        out = {"palm": 0.0, "thumb": 0.0, "fingers": 0.0, "obj": 0.0, "other": 0.0}
        for c in obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if not a.startswith(pre) or b in self.body:
                    continue
                F = float(c["force"])
                if self.obj is not None and b == self.obj:
                    out["obj"] += F
                    rest = a[len(pre):]
                    if rest == "":
                        out["palm"] += F
                    elif rest.startswith("Thumb"):
                        out["thumb"] += F
                    else:
                        out["fingers"] += F
                else:
                    out["other"] += F
                    if F > out.get("_top", (0.0, ""))[0]:
                        out["_top"] = (F, f"{a[len(pre):] or 'palm'}>{b}")
        return out

    def __call__(self, pol, obs, action) -> None:
        ex = getattr(pol, "ex", None)
        if ex is None or action is None:
            return
        ctx = ex.ctx
        drv = ctx.blackboard.get(f"arm_{self.side}")
        if drv is None or getattr(drv, "track", None) is None or getattr(drv, "wrist_cmd", None) is None:
            return
        t = float(obs["t"])
        kin = self.kin
        r: dict = {"t": t, "mode": drv.mode, "owner": type(drv.owner).__name__ if drv.owner is not None else ""}
        try:
            p_d, R_d = drv.desired_wrist(t)
        except Exception:                                       # noqa: BLE001
            return
        if drv.mode == "wrist":
            p_plan = p_d + drv.seek * np.asarray(drv.seek_dir, float) + np.asarray(drv.press, float)
        else:
            p_plan = p_d + np.asarray(drv.press, float)
        r["p_plan"], r["R_plan"] = p_plan, R_d
        r["p_cmd"] = np.asarray(drv.wrist_cmd[0], float).copy()
        r["R_cmd"] = np.asarray(drv.wrist_cmd[1], float).copy()
        r["off_p"] = np.asarray(drv.off_p, float).copy()
        r["v_plan"] = np.asarray(drv.track.vel(t), float) if hasattr(drv.track, "vel") else np.zeros(3)
        ik = drv.ik
        r["ik_err"] = float(ik.pos_err_m) if ik is not None else np.nan
        r["ik_rot"] = float(ik.rot_err_rad) if ik is not None else np.nan
        # what binds the IK: joints within 4.5 deg of their range ends (the per-tick solve keeps 4 deg: ArmDriver.margin_deg), keep-outs within 3 mm of their margin
        if ik is not None:
            r["walls"] = ";".join(f"{j[2:] if j[1] == '_' else j}:{m:.1f}" for j, m in (ik.margins or {}).items() if m < 4.5)
            mg = {k.name: (k.margin if k.margin is not None else None) for k in (drv.keep_out or [])}
            cl = []
            for kname, groups in (getattr(ik, "clearances", None) or {}).items():
                for gname, v in groups.items():
                    m_ = mg.get(kname)
                    m_ = m_ if m_ is not None else {"upper": 0.01, "forearm": 0.01, "hand": 0.005, "fingers": 0.003}.get(gname, 0.005)
                    if v < m_ + 0.003:
                        cl.append(f"{kname}/{gname}:{1e3 * v:.1f}")
            r["binds"] = ";".join(cl)
        else:
            r["walls"], r["binds"] = "", ""
        kin.sync(obs["mj_qpos"])
        q_meas = kin.get(self.joints)
        if ik is not None and getattr(ik, "qpos", None) is not None:
            kin.d.qpos[:] = ik.qpos
            kin._fk()
            r["p_ik"], R_ik = self._wrist()
            q_ik = kin.get(self.joints)
        else:
            r["p_ik"], q_ik = r["p_cmd"].copy(), {}
        tg = np.asarray(action["targets"], float)
        kin.sync(obs["mj_qpos"])
        kin.set_commanded(tg)
        r["p_tgt"], r["R_tgt"] = self._wrist()
        kin.sync(obs["mj_qpos"])
        kin.set_commanded({n: float(tg[self.idx[n]]) for n in self.arm})
        r["p_B"], _ = self._wrist()
        li = self.li
        r["p_meas"] = np.asarray(obs["link_pos"][li], float).copy()
        r["R_meas"] = _quat_mat(obs["link_quat"][li])
        r["root"] = np.asarray(obs["root_pos"], float).copy()
        r["tc_err"] = float(getattr(drv, "tc_err_m", np.nan))
        r["q_meas"] = np.array([q_meas.get(n, np.nan) for n in self.joints])
        r["q_tgt"] = np.array([float(tg[self.idx[n]]) for n in self.joints])
        r["q_ik"] = np.array([q_ik.get(n, np.nan) for n in self.joints])
        r["qd_meas"] = np.array([float(obs["mj_qvel"][kin.dadr[self.idx[n]]]) for n in self.joints])
        st = action.get("stiffness")
        r["stiff"] = np.asarray(st, float).copy() if st is not None else np.zeros(0)
        fo = self._forces(obs)
        top = fo.pop("_top", (0.0, ""))
        r.update({f"F_{k}": v for k, v in fo.items()})
        r["c_other"] = f"{top[1]}:{top[0]:.1f}" if top[0] > 0 else ""
        if self.obj is not None:
            try:
                o = ctx.scene.obj(self.obj)
                r["obj_pos"] = np.asarray(o.pos, float).copy()
                r["obj_tilt"] = float(o.tilt_deg)
            except Exception:                                   # noqa: BLE001
                r["obj_pos"], r["obj_tilt"] = np.full(3, np.nan), np.nan
        if drv.mode == "object":
            try:
                r["obj_plan"] = np.asarray(drv.track.at(t)[0], float).copy()
            except Exception:                                   # noqa: BLE001
                r["obj_plan"] = np.full(3, np.nan)
        else:
            r["obj_plan"] = np.full(3, np.nan)
        own = drv.owner
        if own is not None and own is not self._last_owner and type(own).__name__.endswith("Reach"):
            self.reach_id += 1
        self._last_owner = own
        if own is not None and type(own).__name__.endswith("Reach") and getattr(own, "G", None) is not None:
            self.goal = (np.asarray(own.G.p, float).copy(), float(getattr(own, "t_app", np.nan)),
                         float(getattr(own, "t_end", np.nan)), float(getattr(own, "t0", np.nan)))
        g = self.goal
        r["goal"] = g[0] if g is not None else np.full(3, np.nan)
        r["t_app"], r["t_end"], r["t_r0"] = (g[1], g[2], g[3]) if g is not None else (np.nan, np.nan, np.nan)
        r["reach_id"] = self.reach_id
        r["steps"] = ",".join(k for k, v in ex.state.items() if v.status == "active")
        r["probe_warm"] = r["probe_rst"] = np.nan
        if (self.probe_every and len(self.rows) % self.probe_every == 0 and drv.mode == "wrist"
                and type(own).__name__.endswith(("Reach", "Grasp")) and r["F_obj"] < 0.3):
            r["probe_warm"], r["probe_rst"] = self._probe(obs, drv, ctx)
        self.rows.append(r)

    def _probe(self, obs, drv, ctx) -> tuple[float, float]:
        """Is this tick's commanded wrist reachable at all (keep-outs, margins as the per-tick solve)? A 150-iteration
        solve warm from the commanded posture, and one with restarts (kin.SEEDS); residuals (m)."""
        from hoigenbench.skills.kin import Pose
        kin = self.kin
        goal = Pose(np.asarray(drv.wrist_cmd[0], float), np.asarray(drv.wrist_cmd[1], float))
        kw = {"trunk_mode": "always"} if drv.trunk else {}
        if drv.trunk and drv.trunk_bounds:
            kw["trunk_bounds"] = drv.trunk_bounds
        out = []
        for rst in (False, True):
            kin.sync(obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            try:
                sol = kin.solve(self.side, goal, trunk=drv.trunk, keep_out=drv.keep_out, w_rot=drv.w_rot,
                                margin_deg=drv.margin_deg, iters=150, restarts=rst, **kw)
                out.append(float(sol.pos_err_m))
            except Exception:                                   # noqa: BLE001
                out.append(np.nan)
        return out[0], out[1]

    # ---------------------------------------------------------------------------------------------------------------
    def arrays(self) -> dict:
        if not self.rows:
            return {}
        keys = self.rows[0].keys()
        out = {}
        for k in keys:
            vals = [r.get(k) for r in self.rows]
            if isinstance(vals[0], str):
                out[k] = np.array(vals, dtype=object)
            else:
                try:
                    out[k] = np.asarray(vals, float)
                except (ValueError, TypeError):
                    out[k] = np.array(vals, dtype=object)
        out["joint_names"] = np.array(self.joints, dtype=object)
        return out


def run(obj: str, seed: int, out: Path, *, family: str = "power", side: str = "R", tune: dict | None = None,
        mode: str = "protocol", max_seconds: float | None = None, keep_log: bool = False, probe_every: int = 0,
        log=print) -> dict:
    """One bench trial with the recorder; writes <out>/trial.json (the bench's) and <out>/track.npz; returns
    {"rec": bench record, "summary": summary(track)}."""
    from hoigenbench.grasp import bench
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    holder: dict = {}
    orig = bench._policy_class

    def patched():
        Base = orig()

        class TrackedPolicy(Base):
            def act(self, obs):
                a = super().act(obs)
                rec = holder.get("rec")
                if rec is None and self.ex is not None:
                    rec = holder["rec"] = Recorder(self.info, side, self.name, probe_every=probe_every)
                if rec is not None:
                    try:
                        rec(self, obs, a)
                    except Exception as e:                      # noqa: BLE001 - diagnostics never break a run
                        holder.setdefault("errors", []).append(repr(e)[:200])
                return a
        return TrackedPolicy

    bench._policy_class = patched
    try:
        rec = bench.run_trial(obj, family, side, seed, out, tune=tune, mode=mode, max_seconds=max_seconds,
                              keep_log=keep_log, log=log)
    finally:
        bench._policy_class = orig
    R = holder.get("rec")
    tr = R.arrays() if R is not None else {}
    if tr:
        np.savez_compressed(out / "track.npz", **tr)
    summ = summary(tr) if tr else {}
    summ["recorder_errors"] = holder.get("errors", [])[:5]
    summ["bench"] = {k: rec.get(k) for k in ("object", "family", "side", "seed", "success", "held", "stage_reached",
                                               "stage_index", "tune")}
    (out / "tracking.json").write_text(json.dumps(summ, indent=1, default=float))
    return {"rec": rec, "summary": summ}


# ---- analysis ------------------------------------------------------------------------------------------------------
def _stats(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "median": round(float(np.median(x)), 2), "p95": round(float(np.percentile(x, 95)), 2),
            "max": round(float(np.max(x)), 2)}


def decompose(tr: dict) -> dict:
    """Per-tick error vectors (m): total and the five stages, plus along / across the planned velocity."""
    e = {"total": tr["p_meas"] - tr["p_plan"], "int": tr["p_cmd"] - tr["p_plan"], "ik": tr["p_ik"] - tr["p_cmd"],
         "filt": tr["p_tgt"] - tr["p_ik"], "trunk": tr["p_B"] - tr["p_tgt"], "arm": tr["p_meas"] - tr["p_B"]}
    v = tr["v_plan"]
    sp = np.linalg.norm(v, axis=1)
    u = np.where(sp[:, None] > 1e-3, v / np.maximum(sp, 1e-9)[:, None], 0.0)
    # with no planned motion, "along" is the direction to the goal
    g = tr["goal"] - tr["p_plan"]
    gn = np.linalg.norm(g, axis=1)
    u = np.where((sp[:, None] <= 1e-3) & (gn[:, None] > 1e-3), g / np.maximum(gn, 1e-9)[:, None], u)
    al = np.sum(e["total"] * u, axis=1)
    e["along"] = al
    e["across"] = np.linalg.norm(e["total"] - al[:, None] * u, axis=1)
    e["speed"] = sp
    return e


def phases(tr: dict) -> dict:
    """Boolean masks over the ticks (see the module docstring)."""
    t = tr["t"]
    n = len(t)
    touch = tr["F_obj"] > 0.3
    reach_like = np.array([("Reach" in o) or ("WrapGrasp" in o) or ("Grasp" in o) for o in tr["owner"]])
    wrist = np.array([m == "wrist" for m in tr["mode"]])
    # first contact with the target within each reach attempt
    first = np.full(n, np.inf)
    for rid in np.unique(tr["reach_id"]):
        m = tr["reach_id"] == rid
        idx = np.nonzero(m & touch)[0]
        if len(idx):
            first[m] = t[idx[0]]
    pre = t < first
    dist = np.linalg.norm(tr["p_plan"] - tr["goal"], axis=1)
    final15 = reach_like & wrist & pre & (dist < 0.15)
    approach = reach_like & wrist & pre & (t >= tr["t_app"])
    hold = np.array([m == "object" for m in tr["mode"]])
    return {"final15": final15, "approach": approach, "hold": hold, "pre_touch_reach": reach_like & wrist & pre,
            "first_touch_t": float(np.min(first)) if np.isfinite(np.min(first)) else None}


def ik_jumps(tr: dict) -> dict:
    """Per-tick changes of the IK output (arm joints, deg) and of its wrist (mm): the largest, and how many ticks
    exceed 2 deg (chosen) on any arm joint."""
    names = list(tr["joint_names"])
    arm = [i for i, n in enumerate(names) if not n.startswith(("Spine", "Chest"))]
    q = tr["q_ik"][:, arm]
    dq = np.degrees(np.abs(np.diff(q, axis=0)))
    dq = np.where(np.isfinite(dq), dq, 0.0)
    dp = np.linalg.norm(np.diff(tr["p_ik"], axis=0), axis=1) * 1e3
    dmax = dq.max(axis=1) if dq.size else np.zeros(0)
    k = int(np.argmax(dmax)) if len(dmax) else 0
    return {"max_deg": round(float(dmax.max()), 2) if len(dmax) else None,
            "joint": names[arm[int(np.argmax(dq[k]))]] if len(dmax) else None,
            "t": round(float(tr["t"][k + 1]), 3) if len(dmax) else None,
            "ticks_over_2deg": int(np.sum(dmax > 2.0)), "wrist_step_max_mm": round(float(dp.max()), 1) if len(dp) else None}


def summary(tr: dict) -> dict:
    if not tr or len(tr.get("t", [])) == 0:
        return {}
    e = decompose(tr)
    ph = phases(tr)
    out: dict = {"ticks": int(len(tr["t"])), "first_touch_t": ph["first_touch_t"], "ik_jumps": ik_jumps(tr)}
    for name in ("final15", "approach", "hold", "pre_touch_reach"):
        m = ph[name]
        if not np.any(m):
            out[name] = {"n": 0}
            continue
        d = {"err_mm": _stats(1e3 * np.linalg.norm(e["total"][m], axis=1)),
             "across_mm": _stats(1e3 * e["across"][m]), "along_mm": _stats(1e3 * e["along"][m]),
             "rot_deg": _stats([_ang_deg(a, b) for a, b in zip(tr["R_meas"][m], tr["R_plan"][m])])}
        for k in ("int", "ik", "filt", "trunk", "arm"):
            d[f"{k}_mm"] = _stats(1e3 * np.linalg.norm(e[k][m], axis=1))
        if name == "hold" and "obj_plan" in tr and "obj_pos" in tr:
            d["obj_err_mm"] = _stats(1e3 * np.linalg.norm(tr["obj_pos"][m] - tr["obj_plan"][m], axis=1))
            d["hand_vs_cmd_mm"] = _stats(1e3 * np.linalg.norm(tr["p_meas"][m] - tr["p_cmd"][m], axis=1))
        d["t"] = [round(float(tr["t"][m][0]), 3), round(float(tr["t"][m][-1]), 3)]
        out[name] = d
    return out


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="arm_tracking")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--object", required=True)
    r.add_argument("--family", default="power")
    r.add_argument("--side", default="R")
    r.add_argument("--seeds", default="101")
    r.add_argument("--run", required=True)
    r.add_argument("--tune", default=None, help="JSON dict of family TUNE keys")
    r.add_argument("--mode", default="protocol")
    r.add_argument("--max-seconds", type=float, default=None)
    r.add_argument("--keep-log", action="store_true")
    r.add_argument("--probe-every", type=int, default=0)
    s = sub.add_parser("summary")
    s.add_argument("run_dir")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        tune = json.loads(a.tune) if a.tune else None
        for seed in parse_seeds(a.seeds):
            out = RESULTS / a.run / f"{a.object}_{a.family}_{a.side}_s{seed}"
            t0 = time.time()
            res = run(a.object, seed, out, family=a.family, side=a.side, tune=tune, mode=a.mode,
                      max_seconds=a.max_seconds, keep_log=a.keep_log, probe_every=a.probe_every)
            sm = res["summary"]
            f15 = sm.get("final15", {})
            print(json.dumps({"seed": seed, "wall_s": round(time.time() - t0, 1), "stage": res["rec"].get("stage_reached"),
                              "success": res["rec"].get("success"), "final15_err": f15.get("err_mm"),
                              "final15_across": f15.get("across_mm"), "ik_jumps": sm.get("ik_jumps")}), flush=True)
    else:
        rows = []
        for p in sorted(Path(a.run_dir).glob("*/tracking.json")):
            rows.append((p.parent.name, json.loads(p.read_text())))
        for name, sm in rows:
            f = sm.get("final15", {})
            print(name, sm.get("bench", {}).get("stage_reached"), "final15 err", f.get("err_mm"), "across",
                  f.get("across_mm"))


if __name__ == "__main__":
    main()
