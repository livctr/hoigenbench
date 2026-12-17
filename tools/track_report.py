"""track_report.py: where and why the hand departs from the planned path. Reads <run>/track.npz
(written by tools/track_run.py).

    .venv/bin/python tools/track_report.py <run> [t0 t1]          per hand: phases, plan steps, final approaches
    .venv/bin/python tools/track_report.py --census <run> ...      one line per run and phase + the pooled table,
                                                                   per-step pool, trunk servo, final approaches
    .venv/bin/python tools/track_report.py --compare a.json b.json  acceptance metrics of census JSONs side by side
    (--json <file> writes the numbers as JSON as well)

Exact split of the hand (wrist body) position error, per tick k with the arm's ArmDriver active at k-1
(command cmd_{k-1} computed from obs_{k-1}, measured at obs_k):
    total = p_meas_k - p_plan_{k-1}
          = int    (p_cmd - p_plan)_{k-1}        homing / object integral the driver adds on purpose
          + ik     (p_ik - p_cmd)_{k-1}          per-tick IK residual (unreachable goal, keep-outs, walls)
          + filt   (p_tgt - p_ik)_{k-1}          joint target filter (bounded acceleration / pd2 / slew / guard)
          + drift  0 here; joint-space steps (no driver): FK(cmd_{k-1}) at obs_{k-1} - at the step's start state
                   (the pelvis moved since the step began; an upper bound for plans that re-solve from measured poses)
          + root   p_prev_k - p_tgt_{k-1}        the free root (pelvis) moved during the tick
          + trunk  p_B_k - p_prev_k              trunk joints off their targets (trunk servo)
          + arm    p_meas_k - p_B_k              arm joints (clavicle..wrist) off their targets (arm servo)
    (a) IK / plan error = int + ik + filt;  (b) servo error = trunk + arm;  (c) root / trunk share = root + trunk.
    (d) target jump: with the driver on at k-1 and k, |(FK(cmd_k) - FK(cmd_{k-1})) - (p_plan_k - p_plan_{k-1})| (both FK
        at obs_k: the commanded hand step's deviation from the planned step); elsewhere (joint-space paths, idle arm)
        the commanded step's change from the previous tick (a velocity step); "jumps" counts ticks above JUMP_MM.
Shares: each term's projection on the total's direction, summed over ticks / the summed |total| (they add to 100 %).
Phases: carry = driver in object mode; contact = the hand touches the owner step's target object (> 0.05 N);
final = the last FINAL_S before the first touch of the target (no touch in the FINAL_S before); transport = the rest
of wrist mode; blocked = the hand pushes > BLOCK_N on a non-body entity that is neither the target nor the held
object (an obstacle); j-* = the same for a joint-space step (plan = FK of the command on the body state at the step's
start, so "drift" = the root / pelvis moved since then); noplan = no plan this tick (idle arm): only (b) and (d).
Final-approach statistics in --census keep targets the skill named, or inferred ones that are scene objects / parts.
Positions are the hand body origin (wrist); fingertips add the orientation error x ~0.1-0.18 m. The measured hand is
FK of obs mj_qpos (p_fkm) when recorded: obs link_pos is the state at the start of the last physics substep, so it
lags mj_qpos by sim_dt x hand speed (mean 0.3, max 2-3 mm); older track.npz files fall back to link_pos.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

FINAL_S = 0.4          # s, the final approach window (gpu_motion.md: the last 0.4 s)
JUMP_MM = 5.0          # mm per tick of commanded hand step beyond the plan's (0.3 m/s at 60 Hz; chosen)
TOUCH_N = 0.05         # N, obs contact cut
BLOCK_N = 5.0          # N, hand on a non-body entity that is neither its target nor the held object: "blocked" (chosen)
TRUNK_J = ("Spine1_flex", "Spine1_lat", "Spine1_rot", "Spine2_flex", "Spine2_lat", "Spine2_rot", "Chest_flex", "Chest_lat",
           "Chest_rot")
TERMS = ("int", "ik", "filt", "drift", "root", "trunk", "arm")
PHASES = ("transport", "final", "contact", "carry", "j-transport", "j-final", "j-contact", "blocked", "noplan")


def _ang(Ra, Rb) -> np.ndarray:
    M = np.einsum("...ij,...kj->...ik", Ra, Rb)
    c = np.clip(0.5 * (np.trace(M, axis1=-2, axis2=-1) - 1.0), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def load(run) -> dict:
    p = Path(run)
    f = p / "track.npz" if p.is_dir() else p
    z = np.load(f, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta"}
    d["meta"] = json.loads(str(z["meta"]))
    d["run"] = str(p)
    if "objects" not in d["meta"]:
        lm = (p if p.is_dir() else p.parent) / "log_meta.json"
        d["meta"]["objects"] = json.loads(lm.read_text()).get("object_names", []) if lm.exists() else None
    return d


def analyse(d: dict, t0: float | None = None, t1: float | None = None) -> dict:
    """Per side: per-tick arrays of the split (mm), phase labels, owner steps; NaN where undefined."""
    meta = d["meta"]
    t = d["t"]
    T = len(t)
    dt = float(np.median(np.diff(t))) if T > 1 else 1 / 60
    nfin = int(round(FINAL_S / dt))
    out = {"t": t, "dt": dt, "sides": {}}
    links = set(meta.get("links") or [])
    objs = meta.get("objects")
    ents = meta["entities"]
    is_body = np.array([(e in links) if links else e.startswith(("Hips", "Spine", "Chest", "Neck", "Head", "Left", "Right"))
                        for e in ents])
    for j, s in enumerate(meta["sides"]):
        on = d["drv_on"][:, j].astype(bool)
        mode = d["mode"][:, j]
        ast_ = d["arm_step"][:, j].astype(int) if "arm_step" in d else np.full(T, -1)
        pjs = d["p_js"][:, j] if "p_js" in d else np.full((T, 3), np.nan)
        js = (~on) & (ast_ >= 0) & np.isfinite(pjs).all(axis=1)          # joint-space plan estimate this tick
        E = {k: np.full((T, 3), np.nan) for k in TERMS + ("total", "a", "b")}
        prv = np.zeros(T, bool)                                # driver plan valid for the pair (k-1 -> k)
        prv[1:] = on[:-1]
        pjv = np.zeros(T, bool)                                # joint-space plan valid for the pair
        pjv[1:] = js[:-1]
        k = np.nonzero(prv)[0]
        km = k - 1
        pp, pc, pi, pt = d["p_plan"][km, j], d["p_cmd"][km, j], d["p_ik"][km, j], d["p_tgt"][km, j]
        PM = d["p_fkm"] if "p_fkm" in d else d["p_meas"]          # FK of mj_qpos: obs link_pos lags it by one
        pv, pB, pm = d["p_prev"][k, j], d["p_B"][k, j], PM[k, j]  # physics substep (sim_dt x hand speed, <= 3 mm)
        E["int"][k], E["ik"][k], E["filt"][k], E["drift"][k] = pc - pp, pi - pc, pt - pi, 0.0
        E["root"][k], E["trunk"][k], E["arm"][k] = pv - pt, pB - pv, pm - pB
        E["total"][k] = pm - pp
        E["a"][k] = pt - pp
        kj = np.nonzero(pjv)[0]
        kjm = kj - 1
        pp, pt = pjs[kjm], d["p_tgt"][kjm, j]
        pv, pB, pm = d["p_prev"][kj, j], d["p_B"][kj, j], PM[kj, j]
        for x in ("int", "ik", "filt", "a"):
            E[x][kj] = 0.0
        E["drift"][kj] = pt - pp
        E["root"][kj], E["trunk"][kj], E["arm"][kj] = pv - pt, pB - pv, pm - pB
        E["total"][kj] = pm - pp
        k = np.nonzero(prv | pjv)[0]
        # servo (b) exists on every tick >= 1 (also with no plan)
        E["b"][1:] = PM[1:, j] - d["p_prev"][1:, j]
        trunk_all = np.full((T, 3), np.nan)
        trunk_all[1:] = d["p_B"][1:, j] - d["p_prev"][1:, j]
        root_all = np.full((T, 3), np.nan)
        root_all[1:] = d["p_prev"][1:, j] - d["p_tgt"][:-1, j]
        # fingertips (distal links, same finger posture carried by the hand pose): worst finger, total and servo
        tip_tot = np.full(T, np.nan)
        tip_b = np.full(T, np.nan)
        if "p_tips" in d and np.isfinite(d["p_tips"][:, j]).any():
            tp, pmj, Rm = d["p_tips"][:, j], d["p_meas"][:, j], d["R_meas"][:, j]
            rel = np.einsum("tji,tfj->tfi", Rm, tp - pmj[:, None, :])          # R_meas^T (tip - p_meas)

            def worst(P, Rp, idx):
                tpl = P[:, None, :] + np.einsum("tij,tfj->tfi", Rp, rel[idx])
                return np.nanmax(np.linalg.norm(tp[idx] - tpl, axis=2), axis=1)
            i1 = np.arange(1, T)
            tip_b[1:] = worst(d["p_prev"][i1, j], d["R_prev"][i1, j], i1)
            kd_ = np.nonzero(prv)[0]
            if len(kd_):
                tip_tot[kd_] = worst(d["p_plan"][kd_ - 1, j], d["R_plan"][kd_ - 1, j], kd_)
            if "R_js" in d:
                kj_ = np.nonzero(pjv)[0]
                if len(kj_):
                    tip_tot[kj_] = worst(pjs[kj_ - 1], d["R_js"][kj_ - 1, j], kj_)
        # rotation (deg)
        rot = {x: np.full(T, np.nan) for x in ("total", "a", "b")}
        kd = np.nonzero(prv)[0]
        rot["total"][kd] = _ang(d["R_meas"][kd, j], d["R_plan"][kd - 1, j])
        rot["a"][kd] = _ang(d["R_tgt"][kd - 1, j], d["R_plan"][kd - 1, j])
        rot["b"][1:] = _ang(d["R_meas"][1:, j], d["R_prev"][1:, j])
        # (d) jumps
        cvec = np.full((T, 3), np.nan)                        # commanded hand step at fixed body state
        cvec[1:] = d["p_tgt"][1:, j] - d["p_prev"][1:, j]
        cmd_step = np.linalg.norm(cvec, axis=1)
        plan_step = np.full(T, np.nan)
        both = np.zeros(T, bool)
        both[1:] = on[1:] & on[:-1]
        ib = np.nonzero(both)[0]
        pvec = np.full((T, 3), np.nan)
        pvec[ib] = d["p_plan"][ib, j] - d["p_plan"][ib - 1, j]
        plan_step[ib] = np.linalg.norm(pvec[ib], axis=1)
        # (d) jump: with a driver plan on both ticks, |commanded step - planned step|; elsewhere (joint-space path,
        # idle) the commanded step's change from the last tick (a velocity step: smooth min-jerk paths stay < ~3 mm)
        excess = np.full(T, np.nan)
        excess[ib] = np.linalg.norm(cvec[ib] - pvec[ib], axis=1)
        oth = np.zeros(T, bool)
        oth[2:] = ~both[2:]
        io = np.nonzero(oth)[0]
        excess[io] = np.linalg.norm(cvec[io] - cvec[io - 1], axis=1)
        resume = np.zeros(T, bool)                              # driver resumes after >= 1 tick off
        resume[1:] = on[1:] & ~on[:-1]
        # planned velocity direction for the lag / off-path split
        vdir = np.full((T, 3), np.nan)
        vp = np.zeros((T, 3))
        vp[ib] = d["p_plan"][ib, j] - d["p_plan"][ib - 1, j]
        n = np.linalg.norm(vp, axis=1)
        ok = n > 1e-5
        vdir[ok] = vp[ok] / n[ok, None]
        # phases. Target: the driver owner's target object; else the next non-body entity this hand touches while the
        # same arm step (or the next one) is active (joint-space / press skills name no target)
        F = d["F_hand"][:, j, :]
        nb = F[:, ~is_body] if is_body.any() else F
        nb_idx = np.nonzero(~is_body)[0] if is_body.any() else np.arange(F.shape[1])
        tgt = d["target"][:, j].astype(int)
        seg = np.where(ast_ >= 0, ast_, d["owner"][:, j].astype(int))
        eff = tgt.copy()
        nxt = -1
        nxt_seg = None
        for i in range(T - 1, -1, -1):                         # backward: the next touched non-body entity
            hit = np.nonzero(nb[i] > TOUCH_N)[0]
            if len(hit):
                nxt = int(nb_idx[hit[np.argmax(nb[i, hit])]])
                nxt_seg = seg[i]
            if eff[i] < 0 and nxt >= 0 and seg[i] >= 0:
                eff[i] = nxt
        last = -1
        for i in range(T):                                     # a driver target carries forward through wrist mode
            if tgt[i] >= 0:
                last = tgt[i]
            elif mode[i] == 1 and on[i] and last >= 0 and eff[i] < 0:
                eff[i] = last
        touch = np.array([eff[i] >= 0 and F[i, eff[i]] > TOUCH_N for i in range(T)])
        phase = np.array(["noplan"] * T, dtype=object)
        phase[prv & (mode == 2)] = "carry"
        wr = prv & (mode != 2)
        phase[wr] = "transport"
        phase[wr & touch] = "contact"
        phase[pjv] = "j-transport"
        phase[pjv & touch] = "j-contact"
        held = d["held"][:, j].astype(int)
        obst = F[:, ~is_body].copy() if is_body.any() else F.copy()
        cols = nb_idx
        for i in range(T):                                     # forces on entities other than target / held
            for e in (eff[i], held[i]):
                if e >= 0:
                    w = np.nonzero(cols == e)[0]
                    if len(w):
                        obst[i, w[0]] = 0.0
        blocked = (obst.max(axis=1) > BLOCK_N) & (prv | pjv)
        onsets, named = [], set()
        for i in range(1, T):
            if touch[i] and not touch[max(0, i - nfin):i].any():
                onsets.append(i)
                lo = max(0, i - nfin)
                if tgt[i] >= 0 or (tgt[lo:i] == eff[i]).any():   # the skill named this target (else inferred)
                    named.add(i)
                elif objs is not None:                         # inferred: keep objects and their parts only (not
                    nm = ents[eff[i]]                          # the table / chair / wall a Home lands on)
                    if nm in objs or any(nm.startswith(o + "_") for o in objs):
                        named.add(i)
                sel = np.arange(lo, i)
                sel = sel[(wr[sel] | pjv[sel]) & ~touch[sel]]
                phase[sel] = np.where(pjv[sel], "j-final", "final")
        phase[blocked] = "blocked"
        if t0 is not None or t1 is not None:
            win = (t >= (t0 if t0 is not None else -1e9)) & (t <= (t1 if t1 is not None else 1e9))
        else:
            win = np.ones(T, bool)
        mm = {kk: 1e3 * v for kk, v in E.items()}
        out["sides"][s] = {"E": mm, "trunk_all": 1e3 * trunk_all, "root_all": 1e3 * root_all, "rot": rot,
                           "cmd_step": 1e3 * cmd_step, "plan_step": 1e3 * plan_step, "excess": 1e3 * excess,
                           "resume": resume, "vdir": vdir, "phase": phase, "onsets": onsets, "named": named, "touch": touch,
                           "tip_tot": 1e3 * tip_tot, "tip_b": 1e3 * tip_b,
                           "eff": eff, "owner": seg, "win": win, "prv": prv | pjv, "on": on,
                           "ik_err": 1e3 * d["ik_err"][:, j], "mode": mode,
                           "sum_err": float(np.nanmax(np.abs(sum(mm[x] for x in TERMS) - mm["total"]))) if len(k) else 0.0}
    return out


def _nrm(x):
    return np.linalg.norm(x, axis=-1)


def stats(S: dict, sel: np.ndarray) -> dict:
    """Numbers for the ticks `sel` (bool) of one side."""
    E = S["E"]
    r = {"n": int(sel.sum())}
    if r["n"] == 0:
        return r
    tot = E["total"][sel]
    good = np.isfinite(tot).all(axis=1)
    if good.any():
        nt = _nrm(tot[good])
        u = tot[good] / np.maximum(nt, 1e-9)[:, None]
        r["total_pk"], r["total_mn"] = float(nt.max()), float(nt.mean())
        r["total_p95"] = float(np.percentile(nt, 95))
        for x in TERMS + ("a",):
            v = E[x][sel][good]
            r[f"{x}_mn"] = float(_nrm(v).mean())
            r[f"{x}_pk"] = float(_nrm(v).max())
            r[f"{x}_share"] = float((v * u).sum() / max(nt.sum(), 1e-9))
        vd = S["vdir"][sel][good]
        okv = np.isfinite(vd).all(axis=1)
        if okv.any():
            along = (tot[good][okv] * vd[okv]).sum(axis=1)
            across = _nrm(tot[good][okv] - along[:, None] * vd[okv])
            r["lag_mn"], r["offpath_mn"] = float(np.mean(-along)), float(np.mean(across))
            r["offpath_pk"] = float(across.max())
        rt = S["rot"]["total"][sel][good]
        r["rot_mn"] = float(np.nanmean(rt)) if np.isfinite(rt).any() else float("nan")
        r["rot_pk"] = float(np.nanmax(rt)) if np.isfinite(rt).any() else float("nan")
        r["ikres_mn"] = float(np.nanmean(S["ik_err"][sel][good]))
    b = E["b"][sel]
    gb = np.isfinite(b).all(axis=1)
    if gb.any():
        nb = _nrm(b[gb])
        r["b_mn"], r["b_pk"] = float(nb.mean()), float(nb.max())
        r["trunk_all_mn"] = float(np.nanmean(_nrm(S["trunk_all"][sel][gb])))
        r["root_all_mn"] = float(np.nanmean(_nrm(S["root_all"][sel][gb])))
    for key in ("tip_tot", "tip_b"):
        v = S[key][sel]
        if np.isfinite(v).any():
            r[f"{key}_mn"], r[f"{key}_pk"] = float(np.nanmean(v)), float(np.nanmax(v))
    ex = S["excess"][sel]
    if np.isfinite(ex).any():
        r["jump_pk"] = float(np.nanmax(ex))
        r["jumps"] = int(np.nansum(ex > JUMP_MM))
        r["cmd_step_pk"] = float(np.nanmax(S["cmd_step"][sel]))
    return r


def _f(x, w=5, p=1):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-".rjust(w)
    return f"{x:{w}.{p}f}"


def report(run, t0=None, t1=None, out=print) -> dict:
    d = load(run)
    A = analyse(d, t0, t1)
    meta = d["meta"]
    steps, ents = meta["steps"], meta["entities"]
    t = A["t"]
    res = {"run": str(run), "meta": {k: meta.get(k) for k in ("slug", "bench", "seed", "success", "start")},
           "sides": {}}
    out(f"== {run}  ({len(t)} ticks, {t[0]:.2f}-{t[-1]:.2f} s{'' if t0 is None else f', window {t0}-{t1} s'})"
        f"  [mm; a = IK/plan, b = servo, c = root+trunk]")
    for s, S in A["sides"].items():
        win = S["win"]
        if not (S["prv"] & win).any() and not np.isfinite(S["E"]["b"][win]).any():
            continue
        R = {"phases": {}, "steps": [], "approaches": []}
        out(f"-- {s} hand  (split exact to {S['sum_err']:.1e} mm)")
        out("   phase      n   |tot| mn   p95    pk | a mn  b mn  c mn | shares %: int   ik  filt drift  root trunk  arm"
            " | lag  offpath | rot deg | jumps pk")
        for ph in PHASES:
            sel = win & (S["phase"] == ph)
            st = stats(S, sel)
            R["phases"][ph] = st
            if st["n"] == 0:
                continue
            c_mn = (st.get("root_mn", 0) + st.get("trunk_mn", 0)) if "root_mn" in st else st.get("trunk_all_mn")
            sh = " ".join(_f(100 * st.get(f"{x}_share", float("nan")), 5, 0) for x in TERMS)
            out(f"   {ph:9s}{st['n']:5d} {_f(st.get('total_mn'))} {_f(st.get('total_p95'))} {_f(st.get('total_pk'))}"
                f" |{_f(st.get('a_mn'))} {_f(st.get('b_mn'))} {_f(c_mn)} |          {sh}"
                f" |{_f(st.get('lag_mn'))} {_f(st.get('offpath_mn'), 6)} | {_f(st.get('rot_mn'))} |"
                f" {st.get('jumps', 0):3d} {_f(st.get('jump_pk'))}")
        out("   step (owner of the driver)          t0-t1 s      n | |tot| mn    pk | a mn  a pk | b mn  b pk |"
            " root trunk |  ik  filt  int | jump pk @t")
        own = S["owner"]
        for si in sorted(set(own[win & (own >= 0)].tolist()), key=lambda i: np.nonzero(own == i)[0][0]):
            sel = win & (own == si)
            st = stats(S, sel)
            ii = np.nonzero(sel)[0]
            jt = ""
            if np.isfinite(S["excess"][sel]).any():
                jk = ii[int(np.nanargmax(S["excess"][sel]))]
                jt = f"@{t[jk]:.2f}"
            st.update({"step": steps[si], "t0": float(t[ii[0]]), "t1": float(t[ii[-1]])})
            R["steps"].append(st)
            out(f"   {steps[si][:34]:34s} {t[ii[0]]:6.2f}-{t[ii[-1]]:6.2f} {st['n']:5d} |"
                f"{_f(st.get('total_mn'))} {_f(st.get('total_pk'))} |{_f(st.get('a_mn'))} {_f(st.get('a_pk'))} |"
                f"{_f(st.get('b_mn'))} {_f(st.get('b_pk'))} |{_f(st.get('root_mn'))} {_f(st.get('trunk_mn'))} |"
                f"{_f(st.get('ik_mn'))} {_f(st.get('filt_mn'))} {_f(st.get('int_mn'))} | {_f(st.get('jump_pk'))} {jt}")
        sel_np = win & (S["phase"] == "noplan")
        if sel_np.any():
            st = stats(S, sel_np)
            out(f"   (no driver: {st['n']} ticks, servo b mn {_f(st.get('b_mn'))} pk {_f(st.get('b_pk'))}, "
                f"jumps {st.get('jumps', 0)} pk {_f(st.get('jump_pk'))} mm/tick)")
        rs = np.nonzero(S["resume"] & win)[0]
        big = [(float(t[i]), float(S["cmd_step"][i])) for i in rs if S["cmd_step"][i] > JUMP_MM]
        if big:
            out(f"   driver resumes with a commanded step > {JUMP_MM} mm: " + ", ".join(f"{a:.2f}s {b:.1f}" for a, b in big[:8]))
        nfin = int(round(FINAL_S / A["dt"]))
        for i in S["onsets"]:
            if not win[i]:
                continue
            sel = np.zeros(len(t), bool)
            sel[max(0, i - nfin):i] = True
            sel &= np.isin(S["phase"], ("final", "j-final"))
            st = stats(S, sel)
            if st["n"] == 0:
                continue
            last = np.nonzero(sel)[0][-1]
            e_last = S["E"]["total"][last]
            st.update({"t_contact": float(t[i]), "target": ents[S["eff"][i]] if S["eff"][i] >= 0 else None,
                       "named": i in S["named"],
                       "step": steps[S["owner"][last]] if S["owner"][last] >= 0 else None,
                       "end_err": float(np.linalg.norm(e_last)) if np.isfinite(e_last).all() else float("nan"),
                       "end_vec": [round(float(v), 1) for v in e_last]})
            R["approaches"].append(st)
            out(f"   final {FINAL_S}s before touching {str(st['target'])[:18]}{'' if st['named'] else ' (inferred)'} at {t[i]:.2f}s (step {str(st['step'])[:24]}):"
                f" |tot| mn {_f(st.get('total_mn'))} pk {_f(st.get('total_pk'))} end {_f(st['end_err'])} {st['end_vec']}"
                f" | a {_f(st.get('a_mn'))} b {_f(st.get('b_mn'))} root {_f(st.get('root_mn'))} trunk {_f(st.get('trunk_mn'))}"
                f" | ik {_f(st.get('ik_mn'))} filt {_f(st.get('filt_mn'))} int {_f(st.get('int_mn'))} arm {_f(st.get('arm_mn'))}"
                f" | offpath {_f(st.get('offpath_mn'))} rot {_f(st.get('rot_mn'))}"
                f" | worst fingertip: tot {_f(st.get('tip_tot_mn'))} servo {_f(st.get('tip_b_mn'))}")
        res["sides"][s] = R
    return res


def census(runs, out=print) -> dict:
    """One line per run x side x phase with data, then the pooled (tick-weighted) table."""
    pool = {ph: {"n": 0, "sum_tot": 0.0, "proj": {x: 0.0 for x in TERMS}, "mn": {x: 0.0 for x in TERMS + ("a", "b")},
                 "nb": 0, "pk": 0.0, "jumps": 0, "all": []} for ph in PHASES}
    fa = []
    rows = []
    trunk_pool = {"static": [], "moving": []}
    step_pool: dict = {}                       # step name -> lists of per-tick |total|, terms, jumps (bench steps repeat)
    out("run                                side phase        n  |tot|mn   pk |  a mn  b mn | int  ik filt drft root trunk arm (% share) | jumps")
    for run in runs:
        try:
            d = load(run)
        except Exception as e:                              # noqa: BLE001
            out(f"{run}: {e!r}")
            continue
        A = analyse(d)
        for s, S in A["sides"].items():
            for ph in PHASES:
                sel = S["phase"] == ph
                st = stats(S, sel)
                if st["n"] == 0 or ("total_mn" not in st and "b_mn" not in st):
                    continue
                rows.append({"run": str(run), "side": s, "phase": ph, **st})
                P = pool[ph]
                if "total_mn" in st:
                    tot = S["E"]["total"][sel]
                    g = np.isfinite(tot).all(axis=1)
                    nt = _nrm(tot[g])
                    u = tot[g] / np.maximum(nt, 1e-9)[:, None]
                    P["n"] += int(g.sum())
                    P["sum_tot"] += float(nt.sum())
                    P["pk"] = max(P["pk"], float(nt.max()))
                    P["all"].append(nt)
                    for x in TERMS:
                        P["proj"][x] += float((S["E"][x][sel][g] * u).sum())
                    for x in TERMS + ("a",):
                        P["mn"][x] += float(_nrm(S["E"][x][sel][g]).sum())
                b = S["E"]["b"][sel]
                gb = np.isfinite(b).all(axis=1)
                P["mn"]["b"] += float(_nrm(b[gb]).sum())
                P["nb"] += int(gb.sum())
                P["jumps"] += st.get("jumps", 0)
                sh = " ".join(_f(100 * st.get(f"{x}_share", float("nan")), 4, 0) for x in TERMS)
                out(f"{str(run)[-34:]:34s} {s}    {ph:9s}{st['n']:5d} {_f(st.get('total_mn'))} {_f(st.get('total_pk'))} |"
                    f"{_f(st.get('a_mn'))} {_f(st.get('b_mn'))} | {sh} | {st.get('jumps', 0)}")
            nfin = int(round(FINAL_S / A["dt"]))
            for i in S["onsets"]:
                sel = np.zeros(len(A["t"]), bool)
                sel[max(0, i - nfin):i] = True
                sel &= np.isin(S["phase"], ("final", "j-final"))
                st = stats(S, sel)
                if st.get("n", 0) and "total_mn" in st:
                    last = np.nonzero(sel)[0][-1]
                    st["end_err"] = float(np.linalg.norm(S["E"]["total"][last]))
                    ents_ = d["meta"]["entities"]
                    st.update({"run": str(run), "side": s, "t_contact": float(A["t"][i]), "named": i in S["named"],
                               "target": ents_[S["eff"][i]] if S["eff"][i] >= 0 else None})
                    fa.append(st)
            steps_ = d["meta"]["steps"]
            for si in sorted(set(S["owner"][S["owner"] >= 0].tolist())):
                sel = (S["owner"] == si) & S["prv"]
                tot = S["E"]["total"][sel]
                g = np.isfinite(tot).all(axis=1)
                if not g.any():
                    continue
                q = step_pool.setdefault(f"{s}:{steps_[si]}", {"runs": 0, "tot": [], "jumps": 0,
                                                               **{x: [] for x in TERMS}})
                q["runs"] += 1
                q["tot"].append(_nrm(tot[g]))
                for x in TERMS:
                    q[x].append(_nrm(S["E"][x][sel][g]))
                ex_ = S["excess"][sel]
                q["jumps"] += int(np.nansum(ex_ > JUMP_MM))
            # trunk servo term on ticks whose trunk targets are static (< 0.5 deg/s): the steady offset
            an = d["meta"]["actuator_names"]
            ti = [an.index(n) for n in TRUNK_J if n in an]
            if ti:
                v = np.zeros(len(A["t"]))
                v[1:] = np.degrees(np.abs(np.diff(d["targets"][:, ti], axis=0)).max(axis=1)) / A["dt"]
                ok = np.isin(S["phase"], ("transport", "final", "contact", "carry", "j-transport", "j-final", "j-contact"))
                tr = _nrm(S["E"]["trunk"])
                for key, m_ in (("static", ok & (v < 0.5)), ("moving", ok & (v >= 5.0))):
                    x = tr[m_]
                    trunk_pool[key].append(x[np.isfinite(x)])
    out("\nPOOLED (tick-weighted over all runs and hands)")
    out("phase        ticks  |tot| mn   p95    pk |  a mn  b mn |  mean |term| mm: int   ik  filt drift  root trunk   arm |"
        " share %: int   ik  filt drift root trunk  arm | jumps")
    pooled = {}
    for ph in PHASES:
        P = pool[ph]
        if P["n"] == 0 and P["nb"] == 0:
            continue
        n = max(P["n"], 1)
        mn = {x: P["mn"][x] / n for x in TERMS + ("a",)}
        mn["b"] = P["mn"]["b"] / max(P["nb"], 1)
        sh = {x: P["proj"][x] / max(P["sum_tot"], 1e-9) for x in TERMS}
        p95 = float(np.percentile(np.concatenate(P["all"]), 95)) if P["all"] else float("nan")
        pooled[ph] = {"ticks": P["n"], "ticks_b": P["nb"], "total_mn": P["sum_tot"] / n, "total_pk": P["pk"], "total_p95": p95,
                      "mn": mn, "share": sh, "jumps": P["jumps"]}
        out(f"{ph:10s}{P['n']:7d} {_f(P['sum_tot'] / n)} {_f(p95)} {_f(P['pk'])} |{_f(mn['a'])} {_f(mn['b'])} |"
            f"                 " + " ".join(_f(mn[x]) for x in TERMS) + " |          " +
            " ".join(_f(100 * sh[x], 4, 0) for x in TERMS) + f" | {P['jumps']}")
    steps_out = {}
    rep = {k: q for k, q in step_pool.items() if q["runs"] >= 2}
    if rep:
        out("\nPER STEP (steps present in >= 2 runs; driver or joint-space plan ticks)")
        out("side:step                       runs  ticks |tot| mn   p95    pk |  int   ik  filt drift trunk   arm | jumps")
        for k, q in rep.items():
            tt = np.concatenate(q["tot"])
            mn = {x: float(np.concatenate(q[x]).mean()) for x in TERMS}
            steps_out[k] = {"runs": q["runs"], "ticks": int(len(tt)), "total_mn": float(tt.mean()),
                            "total_p95": float(np.percentile(tt, 95)), "total_pk": float(tt.max()), "mn": mn,
                            "jumps": q["jumps"]}
            out(f"{k[:30]:30s} {q['runs']:5d} {len(tt):6d} {_f(tt.mean())} {_f(np.percentile(tt, 95))} {_f(tt.max())} |"
                + " ".join(_f(mn[x]) for x in ("int", "ik", "filt", "drift", "trunk", "arm")) + f" | {q['jumps']}")
    trunk_out = {}
    for key, xs in trunk_pool.items():
        x = np.concatenate(xs) if xs else np.zeros(0)
        if len(x):
            trunk_out[key] = {"n": int(len(x)), "mean": float(x.mean()), "p95": float(np.percentile(x, 95))}
            out(f"TRUNK SERVO term with {key} trunk targets: mean {x.mean():.1f} p95 {np.percentile(x, 95):.1f} mm (n {len(x)})")
    fa_all = fa
    fa = [f for f in fa_all if f.get("named")]
    if len(fa_all) > len(fa):
        out(f"({len(fa_all) - len(fa)} final approaches to an INFERRED target (the next entity touched that is no scene object or part "
            f"of one, e.g. the table under a Home) are left out below)")
    if fa:
        e = np.array([x["end_err"] for x in fa])
        m = np.array([x["total_mn"] for x in fa])
        out(f"\nFINAL APPROACHES ({len(fa)}; last {FINAL_S} s before the first touch of the skill's target): |tot| mean "
            f"median {np.median(m):.1f} p90 {np.percentile(m, 90):.1f} mm; at the last tick median {np.median(e):.1f} "
            f"p90 {np.percentile(e, 90):.1f} max {e.max():.1f} mm")
        for x in TERMS + ("a", "b", "tip_tot", "tip_b"):
            v = np.array([f.get(f"{x}_mn", np.nan) for f in fa], float)
            if not np.isfinite(v).any():
                continue
            out(f"   {x:6s} mean |term| median {np.nanmedian(v):5.1f}  p90 {np.nanpercentile(v, 90):5.1f} mm" +
                (f"   share median {100 * np.nanmedian([f.get(f'{x}_share', np.nan) for f in fa]):4.0f} %" if x in TERMS else ""))
    return {"rows": rows, "pooled": pooled, "final_approaches": fa_all, "trunk_servo": trunk_out, "steps": steps_out}


SUITE_STEPS = ("R_reach", "bench_lift", "bench_turn", "bench_home")


def suite_metrics(c: dict) -> dict:
    """The acceptance metrics from a census JSON."""
    P = c.get("pooled", {})
    m = {}
    for ph in ("transport", "final", "carry", "j-transport", "j-final", "j-contact"):
        q = P.get(ph)
        if q and q.get("ticks"):
            m[f"{ph} |tot| mean"] = q["total_mn"]
            m[f"{ph} |tot| p95"] = q.get("total_p95", float("nan"))
            m[f"{ph} trunk mean"] = q["mn"]["trunk"]
            m[f"{ph} filt mean"] = q["mn"]["filt"]
            m[f"{ph} jumps"] = q["jumps"]
    fa = [f for f in c.get("final_approaches", []) if f.get("named")]
    if fa:
        for key, lab in (("total_mn", "final-approach |tot|"), ("end_err", "final-approach end"),
                         ("tip_tot_mn", "final-approach fingertip")):
            v = np.array([f.get(key, np.nan) for f in fa], float)
            if np.isfinite(v).any():
                m[f"{lab} median"] = float(np.nanmedian(v))
                m[f"{lab} p90"] = float(np.nanpercentile(v, 90))
    for k, q in (c.get("steps") or {}).items():
        if k.split(":", 1)[1] in SUITE_STEPS:
            m[f"{k} |tot| p95"] = q["total_p95"]
            m[f"{k} jumps"] = q["jumps"]
    ts = c.get("trunk_servo", {}).get("static")
    if ts:
        m["trunk servo (static targets) mean"] = ts["mean"]
    return m


def compare(paths, out=print) -> dict:
    """--compare base.json new.json [...]: the acceptance metrics side by side (census JSONs)."""
    ms = [suite_metrics(json.loads(Path(p).read_text())) for p in paths]
    keys = list(dict.fromkeys(k for m in ms for k in m))
    out("metric".ljust(40) + "".join(Path(p).parent.name[-14:].rjust(16) for p in paths))
    for k in keys:
        out(k.ljust(40) + "".join(_f(m.get(k), 16, 1) for m in ms))
    return {"paths": list(paths), "metrics": ms}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    js = None
    if "--json" in argv:
        i = argv.index("--json")
        js = argv[i + 1]
        del argv[i:i + 2]
    if argv and argv[0] == "--compare":
        res = compare(argv[1:])
    elif argv and argv[0] == "--census":
        res = census(argv[1:])
    else:
        run = argv[0]
        t0 = float(argv[1]) if len(argv) > 2 else None
        t1 = float(argv[2]) if len(argv) > 2 else None
        res = report(run, t0, t1)
    if js:
        Path(js).write_text(json.dumps(res, default=float, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
