"""track_run.py: a run with a per-tick arm-tracking recorder. Writes <out>/track.npz next to log.npz.

    .venv/bin/python tools/track_run.py <slug> <plan.py> <out_dir> [--start h1] [--max-seconds S] [--video]
    (DEV, not evidence: --from <state.npz> resumes from a snapshot, --dur S sets the episode length; plan env vars
     pass through the environment)
    .venv/bin/python tools/track_run.py --bench <object> --seeds 101-110 <out_root> [--family power] [--side R]

Reference mode is reference/run_ref.py line for line (Env + audit + run_policy + evaluate_run + summary.json);
the only difference is that the policy factory wraps the plan's Policy: after each act() a recorder READS the policy
(its executor's step states and the ArmDriver of each arm) and the observation, and does forward kinematics on its OWN
copy of the private model (kin.Kin), so the run is unchanged (checked: score.json identical to the official one).
Bench mode runs hoigenbench.grasp.bench.run_trial (the gpu_motion section 9 baseline) per seed with the same recorder.

track.npz, per control tick k (obs_k = the observation act() saw; cmd_k = the targets act() returned), sides (L, R):
  t, frame, targets (T, nu)            the act() output
  root_pos, root_quat                  obs_k
  p_meas, R_meas (T, 2, 3[, 3])        the measured hand link ({Left,Right}Hand body) at obs_k
  p_fkm                                FK of the measured state (a check: equals p_meas)
  p_tgt, R_tgt                         FK of cmd_k at obs_k (root, unactuated joints as measured)
  p_prev, R_prev                       FK of cmd_{k-1} at obs_k
  p_B                                  FK of cmd_{k-1}'s ARM joints (clavicle..wrist) with the trunk as measured at obs_k
  drv_on (T, 2)                        the arm's ArmDriver updated its command this tick (else NaN below)
  mode (T, 2)                          0 none / 1 wrist / 2 object (driver mode)
  p_plan, R_plan                       the driver's intended wrist: track pose + seek + press (= wrist_cmd - integral)
  p_cmd, R_cmd                         the driver's IK goal (plan + homing / object integral)
  p_ik, R_ik                           FK of this tick's IK solution;  ik_err (T, 2) its position residual (m)
  owner (T, 2)                         index into meta.steps of the plan step whose skill owns the driver (-1 none)
  arm_step (T, 2)                      index of the active step whose skill claims "<side>_arm" (-1 none)
  p_js, R_js (T, 2, 3[, 3])            FK of cmd_k on the body state (root, all joints) at arm_step's start
  p_tips (T, 2, 5, 3)                  measured distal finger links (Thumb3, Index4, Middle4, Ring4, Pinky4)
  target (T, 2), held (T, 2)           index into meta.entities of the owner's target object / the held object (-1)
  status (T, n_steps)                  0 pending 1 active 2 done 3 failed 4 skipped
  F_hand (T, 2, E)                     contact force (N, > 0.05 N) between that hand's links and entity e
The servo pair is (cmd_{k-1}, obs_k): tools/track_report.py decomposes p_meas_k - p_plan_{k-1} exactly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SIDES = ("L", "R")
STATUS = {"pending": 0, "active": 1, "done": 2, "failed": 3, "skipped": 4}


def _quat_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _ex(w) -> np.ndarray:
    w = np.asarray(w, float)
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class TrackRecorder:
    """Reads the policy after each act(); never writes to it. Own Kin for FK."""

    def __init__(self, info: dict):
        from hoigenbench.skills.kin import Kin, arm_joints
        self.kin = Kin(info)
        self.names = list(info["actuator_names"])
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.arm_idx = [self.idx[n] for s in SIDES for n in arm_joints(s) if n in self.idx]
        links = list(info["link_names"])
        self.hand_li = [links.index(f"{'Left' if s == 'L' else 'Right'}Hand") for s in SIDES]
        sd = {"L": "Left", "R": "Right"}
        self.tip_li = [[links.index(f"{sd[s]}Hand{f}") for f in ("Thumb3", "Index4", "Middle4", "Ring4", "Pinky4")
                        if f"{sd[s]}Hand{f}" in links] for s in SIDES]
        self.links = links
        self.objects = list(info.get("object_names") or [])
        self.entities = list(info.get("entity_names") or [])
        self.js_q = [None, None]                    # mj_qpos at the start of the side's current arm step
        self.js_step = [-1, -1]
        self.ent = {n: i for i, n in enumerate(self.entities)}
        self.steps: list[str] = []
        self.rows: list[dict] = []
        self.prev_tg = None
        self.errors: list[str] = []

    def _wrists(self):
        out = []
        for s in SIDES:
            w = self.kin.wrist(s)
            out.append((np.asarray(w.p, float).copy(), np.asarray(w.R, float).copy()))
        return out

    def _fk_targets(self, mj_qpos, tg):
        self.kin.sync(mj_qpos)
        self.kin.set_commanded(tg)
        return self._wrists()

    def __call__(self, pol, obs, a) -> None:
        if a is None:
            return
        tg = np.asarray(a["targets"] if isinstance(a, dict) else a, float).copy()
        T = float(obs["t"])
        q = obs["mj_qpos"]
        r: dict = {"t": T, "frame": int(obs["frame"]), "targets": tg,
                   "root_pos": np.asarray(obs["root_pos"], float).copy(),
                   "root_quat": np.asarray(obs["root_quat"], float).copy()}
        r["p_meas"] = np.stack([np.asarray(obs["link_pos"][li], float) for li in self.hand_li])
        r["R_meas"] = np.stack([_quat_mat(obs["link_quat"][li]) for li in self.hand_li])
        tips = np.full((2, 5, 3), np.nan)
        for j in (0, 1):
            for f, li in enumerate(self.tip_li[j][:5]):
                tips[j, f] = np.asarray(obs["link_pos"][li], float)
        r["p_tips"] = tips
        self.kin.sync(q)
        r["p_fkm"] = np.stack([x[0] for x in self._wrists()])     # FK of the measured state (check: = p_meas)
        self.kin.set_commanded(tg)
        w = self._wrists()
        r["p_tgt"] = np.stack([x[0] for x in w])
        r["R_tgt"] = np.stack([x[1] for x in w])
        nan3, nan33 = np.full(3, np.nan), np.full((3, 3), np.nan)
        if self.prev_tg is not None:
            w = self._fk_targets(q, self.prev_tg)
            r["p_prev"] = np.stack([x[0] for x in w])
            r["R_prev"] = np.stack([x[1] for x in w])
            self.kin.sync(q)
            self.kin.set_commanded({self.names[i]: float(self.prev_tg[i]) for i in self.arm_idx})
            r["p_B"] = np.stack([x[0] for x in self._wrists()])
        else:
            r["p_prev"] = np.full((2, 3), np.nan)
            r["R_prev"] = np.full((2, 3, 3), np.nan)
            r["p_B"] = np.full((2, 3), np.nan)
        self.prev_tg = tg
        ex = getattr(pol, "ex", None)
        ctx = getattr(ex, "ctx", None)
        # plan steps
        st = np.zeros(0, np.int8)
        skill_step = {}
        if ex is not None and getattr(ex, "plan", None) is not None:
            for s in ex.plan.steps:
                if s.name not in self.steps:
                    self.steps.append(s.name)
                skill_step[id(s.skill)] = s.name
            st = np.zeros(len(self.steps), np.int8)
            for k, v in (getattr(ex, "state", None) or {}).items():
                if k in self.steps:
                    st[self.steps.index(k)] = STATUS.get(v.status, 0)
        r["status"] = st
        # the step that claims each arm (Skill.claims has "<side>_arm"), and the joint-space plan estimate p_js:
        # FK of cmd_k on the body state at that step's start (what a joint-space skill's path means at plan time)
        r["arm_step"] = np.full(2, -1, np.int16)
        r["p_js"] = np.full((2, 3), np.nan)
        r["R_js"] = np.full((2, 3, 3), np.nan)
        if ex is not None and getattr(ex, "plan", None) is not None:
            stt = getattr(ex, "state", None) or {}
            for j, s_ in enumerate(SIDES):
                for stp in ex.plan.steps:
                    v = stt.get(stp.name)
                    if v is not None and v.status == "active" and f"{s_}_arm" in tuple(getattr(stp.skill, "claims", ()) or ()):
                        r["arm_step"][j] = self.steps.index(stp.name)
                        break
                a_s = int(r["arm_step"][j])
                if a_s != self.js_step[j]:
                    self.js_step[j] = a_s
                    self.js_q[j] = np.asarray(q, float).copy() if a_s >= 0 else None
                if self.js_q[j] is not None:
                    self.kin.sync(self.js_q[j])
                    self.kin.set_commanded(tg)
                    wj = self.kin.wrist(s_)
                    r["p_js"][j], r["R_js"][j] = np.asarray(wj.p, float), np.asarray(wj.R, float)
        for key, shape in (("p_plan", (3,)), ("R_plan", (3, 3)), ("p_cmd", (3,)), ("R_cmd", (3, 3)),
                           ("p_ik", (3,)), ("R_ik", (3, 3)), ("off_p", (3,))):
            r[key] = np.full((2,) + shape, np.nan)
        r["ik_err"] = np.full(2, np.nan)
        r["drv_on"] = np.zeros(2, bool)
        r["mode"] = np.zeros(2, np.int8)
        r["owner"] = np.full(2, -1, np.int16)
        r["target"] = np.full(2, -1, np.int16)
        r["held"] = np.full(2, -1, np.int16)
        bb = getattr(ctx, "blackboard", None) or {}
        for j, s in enumerate(SIDES):
            drv = bb.get(f"arm_{s}")
            if drv is None:
                continue
            own = getattr(drv, "owner", None)
            name = None
            o = own
            for _ in range(4):
                if o is None:
                    break
                name = skill_step.get(id(o))
                if name is not None:
                    break
                o = getattr(o, "parent", None)
            if name is not None:
                r["owner"][j] = self.steps.index(name)
            tobj = None
            for o in (own, getattr(own, "parent", None)):
                if o is None:
                    continue
                for attr in ("target_obj", "obj"):
                    v = getattr(o, attr, None)
                    if isinstance(v, str) and v in self.ent:
                        tobj = v
                        break
                if tobj:
                    break
            if tobj:
                r["target"][j] = self.ent[tobj]
            m = getattr(drv, "mode", None)
            r["mode"][j] = 1 if m == "wrist" else 2 if m == "object" else 0
            if m == "object" and isinstance(getattr(drv, "obj", None), str) and drv.obj in self.ent:
                r["held"][j] = self.ent[drv.obj]
            wc = getattr(drv, "wrist_cmd", None)
            tl = getattr(drv, "t_last", None)
            if wc is None or tl is None or abs(float(tl) - T) > 1e-9 or getattr(drv, "track", None) is None:
                continue
            r["drv_on"][j] = True
            p_cmd, R_cmd = np.asarray(wc[0], float), np.asarray(wc[1], float)
            off_p = np.asarray(drv.off_p, float)
            r["p_cmd"][j], r["R_cmd"][j], r["off_p"][j] = p_cmd, R_cmd, off_p
            r["p_plan"][j] = p_cmd - off_p
            r["R_plan"][j] = (_ex(drv.off_R).T @ R_cmd) if m == "object" else R_cmd
            ik = getattr(drv, "ik", None)
            if ik is not None and getattr(ik, "qpos", None) is not None:
                r["ik_err"][j] = float(getattr(ik, "pos_err_m", np.nan))
                self.kin.d.qpos[:] = np.asarray(ik.qpos, float)
                self.kin._fk()
                wk = self.kin.wrist(s)
                r["p_ik"][j], r["R_ik"][j] = np.asarray(wk.p, float), np.asarray(wk.R, float)
        F = np.zeros((2, max(1, len(self.entities))), np.float32)
        pre = ("LeftHand", "RightHand")
        for c in obs.get("contacts") or []:
            for aa, bb_ in ((c["a"], c["b"]), (c["b"], c["a"])):
                for j in (0, 1):
                    if aa.startswith(pre[j]) and not bb_.startswith(pre[j]) and bb_ in self.ent:
                        F[j, self.ent[bb_]] += float(c["force"])
        r["F_hand"] = F
        self.rows.append(r)

    def save(self, path: Path, extra_meta: dict | None = None) -> None:
        if not self.rows:
            return
        n_st = len(self.steps)
        out = {}
        for k in self.rows[0]:
            if k == "status":
                M = np.zeros((len(self.rows), n_st), np.int8)
                for i, r in enumerate(self.rows):
                    M[i, :len(r["status"])] = r["status"]
                out[k] = M
            else:
                out[k] = np.stack([np.asarray(r[k]) for r in self.rows])
        meta = {"sides": list(SIDES), "steps": self.steps, "entities": self.entities, "links": self.links,
                "objects": self.objects, "actuator_names": self.names,
                "status_codes": STATUS, "recorder_errors": self.errors[:10],
                "convention": "servo pair (cmd_{k-1}, obs_k); p_plan = wrist_cmd - off_p",
                "HGB_ARM_TRACK": os.environ.get("HGB_ARM_TRACK")}       # reach.py's A/B switch, if set
        meta.update(extra_meta or {})
        out["meta"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **out)


class Tracked:
    """Wraps a policy instance: act() is the inner act() unchanged; the recorder reads afterwards."""

    def __init__(self, inner, rec: TrackRecorder):
        self._inner, self._rec = inner, rec

    def act(self, obs):
        a = self._inner.act(obs)
        try:
            self._rec(self._inner, obs, a)
        except Exception:                                   # noqa: BLE001 - diagnostics never break a run
            self._rec.errors.append(traceback.format_exc(limit=3)[-400:])
        return a

    def __getattr__(self, name):
        return getattr(self._inner, name)


def run_reference(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("plan")
    ap.add_argument("out")
    ap.add_argument("--start", default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--from", dest="snap", default=None, help="DEV: resume from a snapshot (run_policy start=)")
    ap.add_argument("--dur", type=float, default=None, help="DEV: episode length (s) in memory")
    a = ap.parse_args(argv)
    # plans import their helpers as `from _lib import ...` (run_ref.py's folder on sys.path when run as a script)
    ref_dir = str(REPO / "reference")
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    from hoigenbench.rubric.engine import evaluate_run
    from hoigenbench.sim.env import Env
    from hoigenbench.sim.runner import load_policy, run_policy
    from hoigenbench.skills.audit import audit_run, format_audit
    from hoigenbench.taskkit import perturb
    from hoigenbench.tasks import load_task
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["HGB_ADL_LOG_DIR"] = str(out.resolve())
    task = load_task(a.slug)
    ov = perturb.overrides(a.slug, a.start) if a.start else None
    env = Env(task, overrides=ov, workdir=out)
    if a.dur:
        env.duration_s = float(a.dur)
    env.reset()
    rep = audit_run(env.model, env, env.info)
    (out / "audit.json").write_text(json.dumps({"ok": bool(rep["ok"]), "counts": rep.get("counts"),
                                                "violations": rep.get("violations"), "start": a.start,
                                                "text": format_audit(rep)}, default=str, indent=1))
    Base = load_policy(a.plan)
    holder = {}

    def factory(info):
        inner = Base(info)
        rec = holder["rec"] = TrackRecorder(info)
        return Tracked(inner, rec)

    factory.__name__ = getattr(Base, "__name__", "factory")       # log_meta.json "policy" as run_ref.py writes it
    log = run_policy(task, factory, out, env=env, max_seconds=a.max_seconds, video=a.video, start=a.snap)
    err = log.meta.get("error")
    if holder.get("rec") is not None:
        holder["rec"].save(out / "track.npz", {"slug": a.slug, "plan": a.plan, "start": a.start})
    res = evaluate_run(out, task_id=a.slug)
    ev = [e["id"] for e in res.get("events", []) if e.get("t") is not None]
    weak = {it["id"]: f"{it['points']:.2f}/{it['pts']:g}" for it in res["items"] if it["points"] < it["pts"] - 1e-6}
    summ = {"slug": a.slug, "start": a.start or "official", "total": round(float(res["total"]), 2), "events": ev,
            "weak": weak, "audit_ok": bool(rep["ok"]), "error": (str(err).splitlines()[-1] if err else None)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print("SUMMARY", json.dumps(summ))
    return 0


def run_bench(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--seeds", default="101-110")
    ap.add_argument("--family", default="power")
    ap.add_argument("--side", default="R")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("out")
    a = ap.parse_args(argv)
    from hoigenbench.grasp import bench
    seeds = bench.parse_seeds(a.seeds)
    orig = bench._policy_class
    for seed in seeds:
        out = Path(a.out) / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        holder: dict = {}

        def patched():
            Base = orig()

            class TrackedBench(Base):
                def act(self, obs):
                    act_ = super().act(obs)
                    rec = holder.get("rec")
                    if rec is None:
                        rec = holder["rec"] = TrackRecorder(self.info)
                    try:
                        rec(self, obs, act_)
                    except Exception:                       # noqa: BLE001
                        rec.errors.append(traceback.format_exc(limit=3)[-400:])
                    return act_
            TrackedBench.__name__ = Base.__name__
            return TrackedBench

        bench._policy_class = patched
        try:
            r = bench.run_trial(a.bench, a.family, a.side, seed, out, max_seconds=a.max_seconds, log=lambda *x: None)
        finally:
            bench._policy_class = orig
        if holder.get("rec") is not None:
            holder["rec"].save(out / "track.npz", {"bench": a.bench, "family": a.family, "side": a.side, "seed": seed,
                                                    "success": r.get("success"), "held": r.get("held"),
                                                    "stage": r.get("stage_reached")})
        print("TRIAL", json.dumps({"seed": seed, "success": r.get("success"), "held": r.get("held"),
                                   "stage": r.get("stage_reached"), "error": (r.get("run") or {}).get("error")},
                                  default=str), flush=True)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--bench" in argv:
        return run_bench(argv)
    return run_reference(argv)


if __name__ == "__main__":
    sys.exit(main())
