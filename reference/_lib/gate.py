"""gate: plan-time check of EVERY stage's FULL motion before any sim (reach, posture, per-geom clearance, load margin).

STATUS (2026-12-03): opt-in; the API behind tools/gate.py. Validated on a close_shower_curtain stage copy
and on produce_to_crisper's parked door close (an earlier finding reproduced).

    from _lib import gate as G, stageplan as SP
    ctx = G.env_ctx("my_task")                    # official start (env.reset, no stepping after it); or
    ctx = G.logged_ctx(run_dir, t)                # a logged state of a run (log.npz), or G.logged_ctx(run_dir, snap=npz)
    rows = G.run(stages, ctx)                     # chain mode: each Move starts where the previous one on its arm ended
    rows = G.run(stages, None, logged=run_dir)    # logged mode: each Move re-planned from the run's state at its step start
    print(G.table(rows)); sys.exit(G.exit_code(rows))

Chain mode (the plan-time gate): the stages' own plan functions run in order on ONE predicted state: after each Move the
final knot becomes the commanded AND measured posture of that arm (obs mj_qpos / link_pos / targets rewritten by FK), a
held object rides with the hand, Hand items set the hand shape, Home items go to info["init_targets"], Raw items apply
`gate(gctx)` when given. Objects move only that way (or by a Move's `sweep`): a stage whose goals come from physics
(cloth, a pushed object) is checked on the predicted state (say so) or in logged mode.
Per Move, the checks (FAIL = the stage fails; CAVEAT = reported):
  reach   max goal error <= reach_mm (3) and <= reach_deg (5) (armplan IK residual by FK)
  posture armplan posture="adl" report: a judged arm item past its ADL bound (_lib/posture.py = tools/joint_ranges.py
          table, elevation 90) for > sustain_s (1.0 s) on the sampled spline = FAIL, shorter = CAVEAT; stop bands
          and goal-posture flags = CAVEAT; thumb items ignored (hand shape, not the arm path)
  clear   every (moving part geom, obstacle geom) pair of the sim's own collision set on the sampled spline (armplan's
          exact mj_geomDistance; allow / ignore / held as the Move gives them) against a PER-GEOM margin: margins
          {"[group:]pattern": m} (group = up / fa / hand / fing / held; pattern = fnmatch on the obstacle geom or body
          name) over the armplan defaults; a pair already closer at the start may stay as close near the start (armplan's
          relax rule). Below margin = FAIL with the pair and the time.
  sweep   Move.sweep(ctx) -> [{joint: value}] per goal: each goal is planned as its own segment with the world (a door
          angle, a drawer travel) set to that goal's state: the full-motion reach (a static gate passed a drawer
          pull that was 58-85 mm out of reach at the needed travel).
  load    Move.load(ctx) -> loadhold margin (float or capacity() dict) at the end posture; < need_load (1.5) = FAIL.
  names   allow / ignore / held names or patterns that match nothing = FAIL (the `allow=` wrong-body pitfall).
Stage entry / exit checks are evaluated too: counted in logged mode, shown as info in chain mode (predicted state).
"""
from __future__ import annotations

import fnmatch
import json
import math
import os

import numpy as np

from . import armplan as AP
from . import stageplan as SP

REACH_MM, REACH_DEG = 3.0, 5.0
SUSTAIN_S = 1.0
N_SAMPLES = 41


# ---- contexts ----------------------------------------------------------------------------------------------------
def env_ctx(slug, start=None, workdir=None, overrides=None):
    """A SkillContext at the task's official start (or a perturbed start `start`), as PlanPolicy.act builds it."""
    from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: F401  (the same import path the runner uses)
    from hoigenbench.sim.env import Env
    from hoigenbench.skills.executor import Plan, PlanExecutor
    from hoigenbench.taskkit import perturb
    from hoigenbench.tasks import load_task
    task = load_task(slug)
    ov = overrides if overrides is not None else (perturb.overrides(slug, start) if start else None)
    wd = workdir or os.path.join(os.environ.get("TMPDIR", "/tmp"), f"gate_{slug}_{os.getpid()}")
    os.makedirs(wd, exist_ok=True)
    env = Env(task, overrides=ov, workdir=wd)
    obs = env.reset()
    ex = PlanExecutor(env.info, Plan())
    ctx = ex.ctx
    ctx.obs = obs
    ctx.scene.update(obs)
    ctx.cmd.targets[:] = np.asarray(obs["targets"], float)
    ctx.cmd.stiffness[:] = np.asarray(obs["stiffness"], float)
    ctx.cmd.grip[:] = np.asarray(obs["grip"], float)
    ctx.t = float(obs["t"])
    ctx.env = env
    return ctx


class _Obj:
    def __init__(self, p, q):
        import mujoco
        self.pos, self.quat = np.asarray(p, float), np.asarray(q, float)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.quat)
        self.R = R.reshape(3, 3)


class _Scene:
    def __init__(self, names, P, Q):
        self.names = list(names)
        self.objects = {n: _Obj(p, q) for n, p, q in zip(names, P, Q)}

    def obj(self, n):
        return self.objects[n]

    def update(self, obs):
        for i, n in enumerate(self.names):
            self.objects[n] = _Obj(obs["obj_pos"][i], obs["obj_quat"][i])


class _Cmd:
    def __init__(self, names, tg):
        self.targets = np.asarray(tg, float).copy()
        self.index = {n: i for i, n in enumerate(names)}


class LoggedCtx:
    """A plan-time ctx rebuilt from a run's log.npz at time t (or a snapshot npz with obs_* arrays): .info .obs (mj_qpos,
    targets = the measured posture, link_pos, obj_pos / obj_quat, extra/* logged arrays, contacts []) .cmd .kin .scene
    .blackboard .mark(). No sim (a mock Ctx + extra arrays + link poses)."""

    def __init__(self, run, t=None, snap=None, extra_q=None):
        import mujoco
        from hoigenbench.skills.kin import Kin
        meta = json.load(open(f"{run}/log_meta.json"))
        info = {"scene_xml_path": f"{run}/scene.xml", "actuator_names": list(meta["actuator_names"]),
                "actuator_ranges": [a["range"] for a in meta["actuators"]], "link_names": list(meta["link_names"]),
                "object_names": list(meta["object_names"]), "joint_names": list(meta["joint_names"])}
        if os.path.exists(f"{run}/constants.json"):
            info["constants"] = json.load(open(f"{run}/constants.json"))
        self.info, self.blackboard, self.log, self.run = info, {}, [], run
        m = mujoco.MjModel.from_xml_path(info["scene_xml_path"])
        extra = {}
        if snap is not None:
            z = np.load(snap, allow_pickle=True)
            qp, tg = np.asarray(z["obs_mj_qpos"], float), np.asarray(z["obs_targets"], float)
            P, Q = z["obs_obj_pos"], z["obs_obj_quat"]
            t = float(z["obs_t"]) if "obs_t" in z.files else t
            lp = np.asarray(z["obs_link_pos"], float) if "obs_link_pos" in z.files else None
        else:
            d = np.load(f"{run}/log.npz")
            k = int(np.argmin(np.abs(d["t"] - t)))
            self.frame = k
            qp = m.key("init").qpos.copy() if m.nkey else np.zeros(m.nq)
            jn = info["joint_names"]
            for j in range(m.njnt):
                nm, adr = m.joint(j).name, int(m.jnt_qposadr[j])
                if nm in jn:
                    qp[adr] = d["qpos"][k, jn.index(nm)]
                elif int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    b = m.body(int(m.jnt_bodyid[j])).name
                    if b in info["object_names"]:
                        i = info["object_names"].index(b)
                        qp[adr:adr + 3], qp[adr + 3:adr + 7] = d["obj_pos"][k, i], d["obj_quat"][k, i]
                    else:
                        qp[adr:adr + 3], qp[adr + 3:adr + 7] = d["root_pos"][k], d["root_quat"][k]
                elif f"extra/{m.body(int(m.jnt_bodyid[j])).name}_q" in d.files:
                    qp[adr] = d[f"extra/{m.body(int(m.jnt_bodyid[j])).name}_q"][k]
            P, Q = d["obj_pos"][k], d["obj_quat"][k]
            lp = np.asarray(d["link_pos"][k], float)
            extra = {f[6:]: np.asarray(d[f][k]) for f in d.files if f.startswith("extra/")}
            tg = None
        for nm, v in (extra_q or {}).items():
            qp[int(m.jnt_qposadr[m.joint(nm).id])] = v
        self.kin = Kin(info)
        self.kin.sync(qp)
        if tg is None:                                       # commanded = measured (the log has no targets)
            tg = np.zeros(len(info["actuator_names"]))
            for i, n in enumerate(info["actuator_names"]):
                if self.kin.qadr[i] >= 0:
                    tg[i] = qp[self.kin.qadr[i]]
                elif n in self.kin.curl:
                    a, b, c = self.kin.curl[n]
                    tg[i] = qp[a] + c * qp[b]
        self.t = float(t or 0.0)
        self.obs = {"mj_qpos": qp, "targets": tg, "contacts": [], "t": self.t, "obj_pos": np.asarray(P, float),
                    "obj_quat": np.asarray(Q, float), "extra": extra}
        if lp is not None:
            self.obs["link_pos"] = lp
        self.info["init_targets"] = tg.copy()
        self.cmd = _Cmd(info["actuator_names"], tg)
        self.scene = _Scene(info["object_names"], P, Q)

    def mark(self, **kw):
        self.log.append({"t": self.t, **kw})


def logged_ctx(run, t=None, snap=None, extra_q=None):
    return LoggedCtx(run, t, snap=snap, extra_q=extra_q)


# ---- predicted state ---------------------------------------------------------------------------------------------
def _held_bodies(m, held):
    out = []
    for nm in ([held] if isinstance(held, str) else list(held or ())):
        r = int(m.body_rootid[m.body(nm).id])
        j = int(m.body_jntadr[r])
        if j >= 0:
            out.append((r, int(m.jnt_qposadr[j])))
    return out


def set_state(ctx, q=None, side=None, held=None, world=None):
    """Make posture q ({actuator: rad}) the commanded AND measured posture in ctx (obs mj_qpos / targets / link_pos /
    obj poses), carrying `held` rigidly with `side`'s hand; world = {joint: value} sets scene joints (a door hinge)."""
    import mujoco
    k, m = ctx.kin, ctx.kin.m
    an = list(ctx.info["actuator_names"])
    qp = np.asarray(ctx.obs["mj_qpos"], float).copy()
    tg = np.asarray(ctx.cmd.targets, float).copy()
    k.sync(qp)
    k.set_commanded(tg)
    k._fk()
    hb = m.body(("Right" if side == "R" else "Left") + "Hand").id if side else None
    rel = []
    for r, adr in _held_bodies(m, held):
        Hp, HR = k.d.xpos[hb].copy(), k.d.xmat[hb].reshape(3, 3).copy()
        rel.append((r, adr, HR.T @ (k.d.xpos[r] - Hp), HR.T @ k.d.xmat[r].reshape(3, 3)))
    for n, v in (q or {}).items():
        if n in an:
            tg[an.index(n)] = float(v)
    for jn, v in (world or {}).items():
        qp[int(m.jnt_qposadr[m.joint(jn).id])] = float(v)
    k.sync(qp)
    k.set_commanded(tg)
    k._fk()
    qn = k.d.qpos.copy()
    for r, adr, p, R in rel:
        Hp, HR = k.d.xpos[hb], k.d.xmat[hb].reshape(3, 3)
        qn[adr:adr + 3] = Hp + HR @ p
        qq = np.zeros(4)
        mujoco.mju_mat2Quat(qq, (HR @ R).reshape(-1))
        qn[adr + 3:adr + 7] = qq
    k.sync(qn)
    obs = dict(ctx.obs)
    obs["mj_qpos"], obs["targets"] = qn, tg.copy()
    if "link_pos" in obs:
        obs["link_pos"] = np.array([k.d.xpos[m.body(n).id] for n in ctx.info["link_names"]])
    names = getattr(ctx.scene, "names", None) or ctx.info.get("object_names") or []
    if len(names) and "obj_pos" in obs:
        P, Q = np.array(obs["obj_pos"], float), np.array(obs["obj_quat"], float)
        for i, n in enumerate(names):
            try:
                b = m.body(n).id
            except KeyError:                                 # an object without a body of its name (a flex cloth)
                continue
            P[i], Q[i] = k.d.xpos[b], k.d.xquat[b]
        obs["obj_pos"], obs["obj_quat"] = P, Q
    ctx.obs = obs
    ctx.cmd.targets[:] = tg
    try:
        ctx.scene.update(obs)
    except Exception:
        pass


# ---- per-geom clearance ------------------------------------------------------------------------------------------
def _req(margins, group, gname, bname, default):
    best = None
    for pat, v in (margins or {}).items():
        g, _, p = pat.rpartition(":")
        if g and g != group:
            continue
        if fnmatch.fnmatchcase(gname or "", p) or fnmatch.fnmatchcase(bname or "", p):
            best = float(v) if best is None else min(best, float(v))
    return default if best is None else best


def clearance(ctx, side, knots, T, *, hand_q=None, held=None, allow=(), ignore=(), margins=None, n=N_SAMPLES):
    """Per-geom clearance of a joint path (knots from the CURRENT commanded posture of ctx): worst slack per
    (group, obstacle body) {key: (gap mm, required mm, t)} and the violations [(slack mm, group, a body, b geom, t)]."""
    M = AP.Model(ctx, side, held=held, allow=allow, ignore=ignore, hand_q=hand_q or (knots[-1] if knots else None))
    alln = M.names + M.hn
    Q = [M.q0.copy()]
    for kq in knots:
        q = Q[-1].copy()
        for nm, v in kq.items():
            if nm in alln:
                q[alln.index(nm)] = float(v)
        Q.append(q)
    M.rebase(Q[0])
    if not len(M.pa):
        return {}, []
    m, d, mj = M.m, M.d, M.mj
    req = np.array([_req(margins, M.pga[i], m.geom(int(M.pb[i])).name, m.body(int(m.geom_bodyid[M.pb[i]])).name,
                         M.margin[M.pga[i]]) for i in range(len(M.pa))])
    sp = AP._Spline(M, Q)
    ft = np.zeros(6)
    worst, viol = {}, []
    M.set(Q[-1])
    p_end = M.wrist()[0]
    for t in np.linspace(0.0, float(T), n):
        M.set(sp.at(float(AP.minjerk(t / max(T, 1e-9)))))
        at_goal = float(np.linalg.norm(M.wrist()[0] - p_end)) < 0.03
        cd = np.linalg.norm(d.geom_xpos[M.pa] - d.geom_xpos[M.pb], axis=1) - M.rb + M.poff
        for i in np.nonzero(cd < req + 0.02)[0]:
            dmax = float(req[i] + 0.02)
            v = mj.mj_geomDistance(m, d, int(M.pa[i]), int(M.pb[i]), dmax, ft) + float(M.poff[i])
            if v >= dmax:
                continue
            # armplan's own rule with this pair's margin: a pair closer at the start may stay that close near it
            # (relaxing by 0.15 mm per mm of hand travel past 5 cm); 1 mm (2.5 mm at the goal) tolerance
            r = M.req(str(M.pkey[i]), float(req[i]), True) - (0.0025 if at_goal else 0.001)
            key = f"{M.pga[i]}-{m.body(int(m.geom_bodyid[M.pb[i]])).name}"
            if key not in worst or v - r < worst[key][0] - worst[key][1]:
                worst[key] = (v, r, float(t), m.body(int(m.geom_bodyid[M.pa[i]])).name, m.geom(int(M.pb[i])).name)
            if v < r - 1e-4:
                viol.append((round(1e3 * (v - r), 1), str(M.pga[i]), m.body(int(m.geom_bodyid[M.pa[i]])).name,
                             m.geom(int(M.pb[i])).name or m.body(int(m.geom_bodyid[M.pb[i]])).name, round(float(t), 2)))
    M.k.sync(ctx.obs["mj_qpos"])
    out = {k_: (round(1e3 * v[0], 1), round(1e3 * v[1], 1), round(v[2], 2), v[3], v[4]) for k_, v in worst.items()}
    viol.sort()
    return out, viol


# ---- evaluation --------------------------------------------------------------------------------------------------
def _posture(rep, sustain_s, thumb=False):
    fails, cav = [], []
    for g in rep.get("goals", ()):
        fl = [f for f in (g.get("posture") or {}).get("flags", []) if thumb or "thumb" not in f]
        if fl:
            cav.append(f"goal{g.get('i')}: " + "; ".join(fl))
    for it, v in (rep.get("posture_path") or {}).items():
        if not thumb and "thumb" in it:
            continue
        txt = f"{it} {v.get('worst_deg')} ({v.get('out_s')} s, adl +{v.get('adl')}, stop {v.get('stop')})"
        if (v.get("adl") or 0) > 0 and (v.get("out_s") or 0) > sustain_s:
            fails.append(txt)
        else:
            cav.append(txt)
    return fails, cav


def _row(stage, item, kind, side=None, **kw):
    r = dict(stage=stage, item=item, kind=kind, side=side, verdict="PASS", err_mm=None, rot_deg=None, T=None, clear=None,
             posture="", load=None, why=[], caveats=[])
    r.update(kw)
    return r


def eval_move(ctx, st, mv, *, margins=None, reach_mm=REACH_MM, reach_deg=REACH_DEG, sustain_s=SUSTAIN_S, apply=True,
              names="fail"):
    """Plan one Move on ctx with its own plan function and check it; returns (row, Result or None)."""
    row = _row(st.name, mv.name, "move", mv.side)
    missing = []
    kw = mv.kw(ctx, missing)
    if missing:
        txt = "names matching nothing in the scene (armplan ignores them silently): " + ", ".join(missing)
        (row["caveats"] if names == "warn" else row["why"]).append(txt)
    segs = []
    try:
        if mv.sweep is not None:
            if mv.goals is None:
                raise SP.StageError("sweep needs goals=")
            worlds, goals = list(mv.sweep(ctx)), list(mv.goals(ctx))
            if len(worlds) != len(goals):
                raise SP.StageError(f"sweep gives {len(worlds)} world states for {len(goals)} goals")
            hq = kw.pop("hand_q")
            for i, (w, g) in enumerate(zip(worlds, goals)):
                set_state(ctx, world=w)
                kk = dict(kw)
                if i > 0:
                    kk.pop("q_start", None)
                h = hq[i] if isinstance(hq, (list, tuple)) else hq
                res = AP.plan_path(ctx, mv.side, [g], hand_q=h, **kk)
                if i == 0 and kw.get("q_start"):
                    set_state(ctx, kw["q_start"])
                cl = _clear_of(ctx, mv, kw, res, h, margins)        # per-geom, with the world at this sweep point
                segs.append((w, res, h, cl))
                if res.knots:
                    _apply(ctx, mv, res)
        else:
            res = mv.plan_fn()(ctx)
            segs.append((None, res, kw.get("hand_q"), _clear_of(ctx, mv, kw, res, kw.get("hand_q"), margins)))
    except SP.StageError as e:
        row.update(verdict="FAIL", why=row["why"] + [str(e)])
        return row, None
    except Exception as e:
        row.update(verdict="FAIL", why=row["why"] + [f"plan raised {e!r}"[:300]])
        return row, None
    errs, rots, T, worst, viol, pf, pc, notes, per = [], [], 0.0, {}, [], [], [], [], []
    for w, res, h, cl in segs:
        rep = res.report
        e_ = [g["err_mm"] for g in rep.get("goals", [])]
        r_ = [g["rot_deg"] for g in rep.get("goals", [])]
        errs += e_
        rots += r_
        T += float(res.T or 0.0)
        f, c = _posture(rep, sustain_s)
        tag = f"[{_wtxt(w)}] " if w else ""
        pf += [tag + x for x in f]
        pc += [tag + x for x in c]
        notes += [tag + str(x)[:120] for x in rep.get("notes", [])[:2]]
        wo, vi = cl if isinstance(cl, tuple) else ({}, [])
        if isinstance(cl, str):
            notes.append(tag + cl)
        for k_, v in wo.items():
            kk = f"{k_} {tag}".strip()
            worst[kk] = v
        viol += [v_ + ((tag.strip(),) if tag else ()) for v_ in vi]
        if w:
            mn = min(wo.values(), key=lambda v: v[0] - v[1]) if wo else None
            per.append(f"{_wtxt(w)}: err {max(e_) if e_ else None} mm / {max(r_) if r_ else None} deg, slack "
                       f"{round(mn[0] - mn[1], 1) if mn else '-'} mm")
    viol.sort()
    if per:
        notes.insert(0, "sweep: " + " | ".join(per))
    em, rd = (max(errs) if errs else None), (max(rots) if rots else None)
    if mv.reach_tol is not None:
        reach_mm, reach_deg = mv.reach_tol
    row.update(err_mm=em, rot_deg=rd, T=round(T, 2), posture="; ".join(pf + pc)[:400] or "natural", caveats=notes)
    if worst:
        k_, v = min(worst.items(), key=lambda kv: kv[1][0] - kv[1][1])
        row["clear"] = f"{v[0]}/{v[1]} mm {k_} ({v[3]} vs {v[4]})"
    if em is None or em > reach_mm or (rd or 0) > reach_deg:
        row["why"].append(f"reach {em} mm / {rd} deg > {reach_mm} / {reach_deg}")
    if pf:
        row["why"].append("posture sustained past ADL: " + "; ".join(pf)[:300])
    if viol:
        row["why"].append(f"clearance: {len(viol)} sample(s) below margin, worst {viol[0]}")
    if pc:
        row["caveats"].append("posture: " + "; ".join(pc)[:300])
    if apply and mv.sweep is None and segs[0][1].knots:
        _apply(ctx, mv, segs[0][1])
    if mv.load is not None:
        try:
            L = mv.load(ctx)
            lm = float(L["margin"] if isinstance(L, dict) else L)
            row["load"] = round(lm, 2)
            if lm < mv.need_load:
                row["why"].append(f"load margin {lm:.2f} < {mv.need_load}")
        except Exception as e:
            row["why"].append(f"load check raised {e!r}"[:200])
    row["verdict"] = "FAIL" if row["why"] else ("CAVEAT" if row["caveats"] else "PASS")
    return row, segs[-1][1]


def _clear_of(ctx, mv, kw, res, hq, margins):
    """clearance() of a planned Move from ctx's CURRENT state (before its knots are applied); a str on error."""
    if not res.knots:
        return {}, []
    if isinstance(hq, (list, tuple)):
        hq = hq[-1]
    mg = dict(mv.margins or {})
    mg.update({k_: v for k_, v in (margins or {}).items() if k_ not in mg})
    try:
        return clearance(ctx, mv.side, res.knots, res.T or 0.5, hand_q=hq, held=kw.get("held"),
                         allow=kw.get("allow", ()), ignore=kw.get("ignore", ()), margins=mg)
    except Exception as e:
        return f"clearance check raised {e!r}"[:160]


def _wtxt(w):
    return ",".join(f"{k}={math.degrees(v):.0f}d" if "hinge" in k else f"{k}={v:.3f}" for k, v in (w or {}).items())


def _apply(ctx, mv, res):
    q = {k_: v for k_, v in res.knots[-1].items()}
    held = mv.kw(ctx, []).get("held")
    set_state(ctx, q, side=mv.side, held=held)


def _apply_item(ctx, it):
    if isinstance(it, SP.Hand):
        q = it.q(ctx) if callable(it.q) else it.q
        set_state(ctx, q)
        return "hand set"
    if isinstance(it, SP.Home):
        init = ctx.info.get("init_targets")
        if init is None:
            return "home: no init_targets"
        an = list(ctx.info["actuator_names"])
        q = {n: float(init[n] if isinstance(init, dict) else init[an.index(n)]) for n in an
             if n.startswith(it.side + "_")}
        set_state(ctx, q)
        return "arm + hand -> init_targets"
    if isinstance(it, SP.Raw):
        if it.gate is not None:
            it.gate(ctx)
            return "gate effect applied"
        return "opaque (not checked)"
    return ""


def _step_times(run):
    d = json.load(open(f"{run}/plan_log.json"))
    return {k_: (v.get("t_start"), v.get("t_end")) for k_, v in d["steps"].items()}


def run(stages, ctx=None, *, logged=None, only=None, margins=None, reach_mm=REACH_MM, reach_deg=REACH_DEG,
        sustain_s=SUSTAIN_S, verbose=True, names="fail"):
    """Gate rows for every stage item (see the module doc). only: stage names to check (chain mode still applies the
    effects of the stages before them)."""
    rows = []
    times = _step_times(logged) if logged else None
    for st in stages:
        chk = only is None or st.name in only
        first = st.items[0].name
        if logged:
            t0 = times.get(first, (None, None))[0]
            ectx = logged_ctx(logged, t0) if t0 is not None else None
        else:
            ectx = ctx
        if chk:
            if ectx is None:
                rows.append(_row(st.name, "(entry)", "entry", verdict="SKIP", why=[f"{first} did not run in {logged}"]))
            elif st.entry is not None:
                ok, why = SP.run_check(st.entry, ectx, "entry")
                rows.append(_row(st.name, "(entry)", "entry", verdict=("PASS" if ok else ("FAIL" if logged else "INFO")),
                                 why=[] if ok else [why], posture=why if ok else ""))
        for it in st.items:
            if logged and not isinstance(it, SP.Move):
                continue
            if logged:
                t0 = times.get(it.name, (None, None))[0]
                if t0 is None:
                    if chk and isinstance(it, SP.Move):
                        rows.append(_row(st.name, it.name, "move", it.side, verdict="SKIP", why=["not run in the log"]))
                    continue
                c = logged_ctx(logged, t0)
            else:
                c = ctx
            if isinstance(it, SP.Move):
                if chk:
                    row, _ = eval_move(c, st, it, margins=margins, reach_mm=reach_mm, reach_deg=reach_deg,
                                       sustain_s=sustain_s, apply=not logged, names=names)
                    if logged:
                        row["caveats"].insert(0, f"logged state t {t0:.2f}")
                    elif st.physics and row["verdict"] != "PASS":
                        row["caveats"].insert(0, f"chain mode on a physics stage (predicted state): was {row['verdict']}: "
                                              + "; ".join(row["why"])[:200])
                        row.update(verdict="INFO", why=[])
                    rows.append(row)
                    if verbose:
                        print(_line(row), flush=True)
                elif not logged:
                    try:
                        res = it.plan_fn()(c)
                        if res.knots:
                            _apply(c, it, res)
                    except Exception as e:
                        rows.append(_row(st.name, it.name, "move", it.side, verdict="FAIL", why=[f"(effect only) {e!r}"[:200]]))
            elif not logged:
                try:
                    note = _apply_item(c, it)
                except Exception as e:
                    note = f"effect raised {e!r}"[:160]
                if chk and isinstance(it, SP.Raw) and it.gate is None:
                    continue
                if chk and note:
                    rows.append(_row(st.name, it.name, type(it).__name__.lower(), getattr(it, "side", None),
                                     verdict="INFO", posture=note))
        if chk and st.exit is not None:
            if logged:
                tn = st.exit_on or [s.name for it in st.items for s in it.steps()][-1]
                t1 = times.get(tn, (None, None))[1]
                xc = logged_ctx(logged, t1) if t1 is not None else None
            else:
                xc = ctx
            if xc is None:
                rows.append(_row(st.name, "(exit)", "exit", verdict="SKIP", why=["exit step did not end in the log"]))
            else:
                ok, why = SP.run_check(st.exit, xc, "exit")
                rows.append(_row(st.name, "(exit)", "exit", verdict=("PASS" if ok else ("FAIL" if logged else "INFO")),
                                 why=[] if ok else [why], posture=why if ok else ""))
    return rows


def _f(v, nd=1):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v))


def _line(r):
    s = (f"{r['stage']:<8} {r['item']:<14} {r.get('side') or '-':<2} {r['verdict']:<6} err {_f(r['err_mm'])} mm "
         f"rot {_f(r['rot_deg'])} T {_f(r['T'], 2)} | clear {r['clear'] or '-'} | posture {r['posture'] or '-'}"
         + (f" | load {r['load']}" if r.get("load") is not None else ""))
    for w in r["why"]:
        s += f"\n    FAIL: {w}"
    for c in r["caveats"]:
        s += f"\n    caveat: {c}"
    return s


def table(rows, title=""):
    L = [f"== GATE {title}".rstrip()]
    L += [_line(r) for r in rows]
    n = {v: sum(1 for r in rows if r["verdict"] == v) for v in ("PASS", "CAVEAT", "FAIL", "INFO", "SKIP")}
    bad = sorted({r["stage"] for r in rows if r["verdict"] == "FAIL"})
    L.append(f"RESULT: {n['PASS']} pass, {n['CAVEAT']} caveat, {n['FAIL']} fail, {n['INFO']} info, {n['SKIP']} skip"
             + (f" | FAILED stages: {', '.join(bad)}" if bad else " | all stages pass"))
    return "\n".join(L)


def exit_code(rows):
    return 1 if any(r["verdict"] == "FAIL" for r in rows) else 0
