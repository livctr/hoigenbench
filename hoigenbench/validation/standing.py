"""Validation of the standing body (body option ``stance: standing``; hoigenbench.sim.stance) against people.

    python -m hoigenbench.validation.standing [--only quiet,sway,push,load,los,reach] [--out DIR] [--jobs 2]

Scenarios (SMPL-X neutral, preset v3 + stance: standing, bare floor; every run through hoigenbench.sim.env.Env, so the
body is exactly what a policy drives):
  quiet   20 s, sway off: where the centre of pressure sits, the feet's loads, the posture (joint angles, joint centres
          against the gravity line), the ankles' intrinsic stiffness against mgh.
  sway    65 s, sway on, seeds 0 (the calibration) and 1, 2 (held out): COP RMS A/P and M/L, mean velocity, 95 % ellipse,
          median frequency.
  push    0.2 s pushes at the chest, forward / backward / sideways: the strategy (A/P from within-foot COP = ankle torque,
          M/L from the feet's load transfer = hip load / unload, Winter 1995 / 1996), the neural response latency, the
          COM excursion and recovery, and the largest push kept without stepping.
  load    the right arm raised forward to the horizontal, empty and with a 1 kg load at the hand (a rig: the load's
          weight applied to the hand as a force, like a wrist weight; not a grasp): COP shift and whether the stance holds.
  los     limits of stability: a slow voluntary lean forward / backward (the ankle targets, the standing body's lean
          command) until the stance is lost; the largest COP excursion as a fraction of foot length.
  reach   a scripted Functional Reach Test: the right arm horizontal, then the trunk bends forward at the hips while
          the body balances, until the stance is lost: reach distance and COP excursion (Duncan 1990; Moriyama 2022).

Labels (the evidence page's kinds): calibrated (a parameter was set from this number), validated
(compared with a human measurement not used to set the model), derived (our arithmetic on published numbers),
descriptive (what the model does; no human comparison). Results: <out>/standing.json and summary.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results" / "body_v3" / "smplx" / "standing"
SUBJECT = {"set": "smplx", "version": "v1_1", "id": "neutral"}
G = 9.81
DEFAULT_IMPEDANCE = None        # e.g. "v4": every scenario on preset v3 + impedance v4 (--impedance)

# Human references (verified 2026-11-14 by a literature check; "AB" read from the abstract / indexed record, "FT" full text,
# "DER" our arithmetic). Each entry: value(s), source, how read.
REFS = {
    "cop_ap_mm": {"value": 51.5, "sd": 18.0, "src": "Yamamoto et al. 2015, Physiol Rep 3:e12329, Table 2 (FT): mean COP "
                  "51.5 +- 18.0 mm anterior to the ankle, 15 men 23 y, quiet stance eyes open"},
    "cop_fl": {"value": 0.445, "sd": 0.055, "src": "Teranishi et al. 2013, J Phys Ther Sci 25:41 (AB): mean A/P COP 44.5 "
               "+- 5.5 % of foot length from the heel, 60 young adults"},
    "hasegawa": {"hip_mm": 14.0, "knee_mm": -24.0, "ankle_mm": -48.0, "knee_deg": -1.6, "ankle_df_deg": 4.0,
                 "src": "Hasegawa et al. 2017, J Anat 230:619, Tables 1, 2, 4 (FT): EOS + force plate, n = 136, 20-69 y: "
                 "joint centres relative to the gravity line through the COP (hip 1.4 cm anterior, knee 2.4 / ankle 4.8 "
                 "cm posterior), knee -1.6 deg (IQR -4.8..1.8), ankle dorsiflexion 4.0 deg (IQR 2.3..5.7)"},
    "stance_width": {"value_m": 0.17, "toe_deg": 14.0, "src": "McIlroy & Maki 1997, Clin Biomech 12:66 (AB): heel "
                     "centres 0.17 m apart, 14 deg between the feet, n = 262"},
    "ankle_k_mgh": {"value": 0.91, "sd": 0.23, "lo": 0.64, "src": "Loram & Lakie 2002, J Physiol 545:1041 (FT): "
                    "intrinsic ankle stiffness 91 +- 23 % of mgh; Casadio et al. 2005, Gait Posture 21:410 (AB): 64 +- 8 %"},
    "sway": {"rms_ap_mm": 3.8, "rms_ml_mm": 2.1, "vel_mm_s": 7.4, "ellipse_cm2": 1.38, "pf50_hz": 0.33,
             "src": "Alonso et al. 2012, Clinics 67:1433, Table 1 (FT; log10 values back-transformed, DER): 100 adults "
             "27 y, eyes open, 60 s: RMS A/P 3.8 / M/L 2.1 mm, velocity 7.4 mm/s, 95 % ellipse 1.38 cm2 (geometric "
             "means); PF50 ~0.33 Hz: Yamamoto et al. 2015 (FT)"},
    "strategy": {"src": "Winter et al. 1996, J Neurophysiol 75:2334 (AB): side-by-side stance, A/P 'totally under "
                 "ankle control', M/L under hip abductor / adductor (load / unload) control; Winter 1995, Gait Posture "
                 "3:193 (AB)"},
    "latency_ms": {"lo": 73, "hi": 110, "src": "Horak & Nashner 1986, J Neurophysiol 55:1369 (AB): automatic postural "
                   "responses 73-110 ms"},
    "los": {"fbos_fl": 0.60, "fwd_frac": 0.66, "src": "King, Judge & Wolfson 1994, J Gerontol 49:M258 (AB): functional "
            "base of support 0.60 +- 0.07 of foot length (< 60 y), forward lean 66 % of it; Schieppati et al. 1994, "
            "EEG Clin Neurophysiol 93:286 (AB): maximal A/P COP displacement ~60 % of foot length"},
    "fr": {"reach_h": (0.22, 0.24), "cop_h": 0.05, "hip_deg": (26.8, 40.2), "src": "Moriyama et al. 2022, PLoS One "
           "(PMC8970498), Table 1 (FT): 21 young adults, reach / height 0.22-0.24, COP excursion / height 0.05, hip "
           "flexion 26.8 / 40.2 deg (two strategy clusters)"},
}


class _Task:
    def __init__(self, spec):
        self.id, self.spec, self.text = spec["id"], spec, ""


def task_spec(sway: bool = False, impedance: str | None = None, duration: float = 70.0, objects=(), furniture=(),
              feet_xy=None) -> dict:
    body = {"preset": "v3", "stance": "standing", **({"sway": "on"} if sway else {}),
            **({"impedance": impedance} if impedance else {})}
    spec = {"id": "standing_validation", "subject": dict(SUBJECT), "body": body,
            "episode": {"duration_s": duration, "control_hz": 60, "sim_dt": 0.002},
            "physics": {"noslip_iterations": 10, "iterations": 300},
            "scene": {"furniture": list(furniture), "objects": list(objects)}}
    if feet_xy is not None:
        spec["initial_pose_args"] = {"feet_xy": list(feet_xy)}
    return spec


def make_env(sway=False, seed=None, impedance=None, **kw):
    from hoigenbench.sim.env import Env
    env = Env(_Task(task_spec(sway=sway, impedance=impedance or DEFAULT_IMPEDANCE, **kw)))
    if seed is not None and env.balance is not None:          # the sway noise sequence (validation only)
        env.balance.seed, env.balance.noise = int(seed), None
    env.stance_end = False                                      # rigs keep stepping; they read stance_lost themselves
    env.reset()
    return env


def foot_length(env) -> tuple[float, float]:
    """(heel back, toe tip) along forward, relative to the ankle midpoint (m): the colliders' sole + stance.FOOT_EXTRA."""
    b = env.balance
    P = np.vstack([b.sole_points(env.data, "Right"), b.sole_points(env.data, "Left")])[:, :2] - b.anchor[:2]
    ap = P @ b.fwd[:2]
    return float(ap.min() - b.heel_extra), float(ap.max() + b.toe_extra)


def run(env, seconds: float, action=None, force=None, stop_lost: bool = True) -> dict:
    """Step `seconds`; action(t, u0) -> targets; force(t, env) -> applied before each tick. Rows of stance extras."""
    u0 = env.info["init_targets"].copy()
    rows = {k: [] for k in ("t", "com", "cop", "xcom", "margin", "loads", "torque", "lost", "hand")}
    hand = env.model.body("RightHand").id
    for k in range(int(round(seconds * env.control_hz))):
        t = (k + 1) / env.control_hz
        env.data.xfrc_applied[:] = 0.0
        if force is not None:
            force(t, env)
        obs = env.step(action(t, u0) if action is not None else u0)
        e = obs["extra"]
        rows["t"].append(obs["t"])
        for key in ("com", "cop", "xcom", "margin", "loads", "torque", "lost"):
            rows[key].append(e[f"stance_{key}"])
        rows["hand"].append(env.data.xpos[hand].copy())
        if stop_lost and e["stance_lost"]:
            break
    return {k: np.asarray(v, float) for k, v in rows.items()}


def mgh_of(env) -> float:
    b = env.balance
    return b.mass * G * b.h


# ---- scenarios -------------------------------------------------------------------------------------------------------
def quiet(seconds: float = 20.0) -> dict:
    import mujoco
    env = make_env()
    r = run(env, seconds)
    q = r["t"] > 5.0
    heel, toe = foot_length(env)
    fl = toe - heel
    cop = r["cop"][q, 0]
    m, d, b = env.model, env.data, env.balance
    # posture: joint angles, joint centres vs the gravity line through the COP (A/P)
    jn = lambda n: float(np.rad2deg(d.qpos[m.jnt_qposadr[m.joint(n).id]]))
    pi = env.scene.pose_info
    cop_w = b.anchor[:2] + float(np.nanmean(cop)) * b.fwd[:2]
    rel = lambda p: float((np.asarray(p)[:2] - cop_w) @ b.fwd[:2])
    hip = 0.5 * (d.xanchor[m.joint("R_hip_flex").id] + d.xanchor[m.joint("L_hip_flex").id])
    knee = 0.5 * (d.xanchor[m.joint("R_knee_flex").id] + d.xanchor[m.joint("L_knee_flex").id])
    ankle = b.anchor
    # ankle dorsiflexion beyond foot-flat with a vertical shank: the shank's forward tilt
    sh = d.xpos[m.body("RightFoot").id] - d.xpos[m.body("RightShin").id]
    shank_tilt = float(np.rad2deg(np.arctan2(-(sh[:2] @ b.fwd[:2]), -sh[2])))
    mujoco.mj_comPos(m, d)
    kin = -m.actuator_biasprm[b.a_ank, 1]
    stature = float(env.scene.body.stature_m)
    out = {
        "cop_ap_mm": 1000 * float(np.nanmean(cop)), "cop_fl_from_heel": float((np.nanmean(cop) - heel) / fl),
        "foot_length_mm": 1000 * fl, "heel_mm": 1000 * heel, "toe_mm": 1000 * toe,
        "com_ap_mm": 1000 * float(np.mean(r["com"][q, 0])), "com_height_m": float(d.subtree_com[b.hips][2]),
        "com_height_frac": float(d.subtree_com[b.hips][2] / stature),
        "loads_frac": (np.mean(r["loads"][q], 0) / (b.mass * G)).tolist(),
        "load_total_frac": float(np.mean(r["loads"][q].sum(1)) / (b.mass * G)),
        "drift_mm": 1000 * float(np.ptp(r["com"][q, 0])),
        "angles_deg": {k: jn(k) for k in ("R_hip_flex", "R_hip_abd", "R_hip_rot", "R_knee_flex", "R_ankle_plantar",
                                           "R_ankle_inv")},
        "shank_tilt_deg": shank_tilt,
        "joint_vs_gravity_line_mm": {"hip": 1000 * rel(hip), "knee": 1000 * rel(knee), "ankle": 1000 * rel(ankle)},
        "heel_sep_m": float(pi.get("heel_sep_m", np.nan)), "toe_out_deg": float(pi.get("toe_out_deg", np.nan)),
        "ankle_k_intrinsic_Nm_rad": float(kin.sum()), "mgh_Nm_rad": mgh_of(env),
        "ankle_k_over_mgh": float(kin.sum() / mgh_of(env)),
        "neural_kp_over_mgh": b.kp_n / mgh_of(env), "neural_kd_over_mgh_s": b.kd_n / mgh_of(env),
        "total_kp_over_mgh": (b.kp_n + b.k_int) / mgh_of(env), "lost": int(r["lost"].max()),
    }
    return out


def sway_stats(r: dict, t0: float = 5.0) -> dict:
    q = r["t"] > t0
    t = r["t"][q]
    out = {}
    for name in ("cop", "com"):
        x = r[name][q]
        x = x - x.mean(0)
        vel = float(np.linalg.norm(np.diff(r[name][q], axis=0), axis=1).sum() / (t[-1] - t[0]))
        area = float(np.pi * 5.991 * np.sqrt(max(np.linalg.det(np.cov(x.T)), 0.0)))
        f = np.fft.rfftfreq(len(x), np.diff(t).mean())
        P = np.abs(np.fft.rfft(x[:, 0])) ** 2
        mk = (f > 0.02) & (f < 5.0)
        c = np.cumsum(P[mk])
        out[name] = {"rms_ap_mm": 1000 * float(x[:, 0].std()), "rms_ml_mm": 1000 * float(x[:, 1].std()),
                     "vel_mm_s": 1000 * vel, "ellipse95_cm2": 1e4 * area,
                     "pf50_hz": float(f[mk][np.searchsorted(c, 0.5 * c[-1])])}
    return out


def sway(seed: int = 0, seconds: float = 65.0) -> dict:
    env = make_env(sway=True, seed=seed)
    r = run(env, seconds)
    return {"seed": seed, **sway_stats(r), "lost": int(r["lost"].max())}


def push(direction: str = "fwd", newton: float = 25.0, dur: float = 0.2, t_push: float = 2.0,
         seconds: float = 6.0) -> dict:
    """A push at the chest (a rig: xfrc_applied on the Chest link for `dur`)."""
    env = make_env()
    b = env.balance
    chest = env.model.body("Chest").id
    vec = {"fwd": b.fwd, "back": -b.fwd, "right": b.rgt, "left": -b.rgt}[direction]

    def force(t, e):
        if t_push <= t < t_push + dur:
            e.data.xfrc_applied[chest, :3] = newton * vec

    r = run(env, seconds, force=force, stop_lost=True)
    t = r["t"]
    pre = t < t_push
    base_com, base_cop = r["com"][pre].mean(0), r["cop"][pre].mean(0)
    base_tau = r["torque"][pre].mean(0)
    ax = 0 if direction in ("fwd", "back") else 1
    sgn = 1.0 if direction in ("fwd", "right") else -1.0
    dcom = sgn * (r["com"][:, ax] - base_com[ax])
    # strategy: A/P -> within-foot COP (ankles) vs load transfer; M/L -> load transfer (hips) vs within-foot (ankles)
    lr = r["loads"]
    frac_r = lr[:, 0] / np.maximum(lr.sum(1), 1e-9)
    # the lateral COP explained by load transfer alone: feet's midpoints at +-half the heel separation (stance frame)
    half = 0.5 * float(env.scene.pose_info.get("heel_sep_m", 0.17))
    cop_transfer = (frac_r - 0.5) * 2 * half
    post = (t >= t_push) & (t < t_push + 1.5)
    if ax == 1:
        dc = r["cop"][post, 1] - base_cop[1]
        tr = cop_transfer[post] - (np.mean(cop_transfer[pre]))
        k = int(np.argmax(np.abs(dc)))
        load_share = float(tr[k] / dc[k]) if abs(dc[k]) > 1e-6 else float("nan")
    else:
        load_share = float(np.max(np.abs(frac_r[post] - 0.5)))      # A/P: the feet keep sharing equally
    # latency: neural torque change beyond 5 % of its peak change after the push
    dt_ = r["torque"][:, ax] - base_tau[ax]
    pk = np.max(np.abs(dt_[t >= t_push])) if np.any(t >= t_push) else 0.0
    on = np.nonzero((t >= t_push) & (np.abs(dt_) > 0.05 * pk))[0]
    lat = float(t[on[0]] - t_push) if len(on) else float("nan")
    # recovery: back within 10 % of the peak excursion
    ipk = int(np.argmax(dcom))
    rec = np.nonzero((np.arange(len(t)) > ipk) & (np.abs(dcom) < 0.1 * dcom[ipk]))[0]
    return {"direction": direction, "N": newton, "dur_s": dur, "impulse_Ns": newton * dur,
            "com_peak_mm": 1000 * float(dcom[ipk]), "t_peak_s": float(t[ipk] - t_push),
            "recovered_s": float(t[rec[0]] - t_push) if len(rec) else None,
            "cop_peak_mm": 1000 * float(np.max(sgn * (r["cop"][:, ax] - base_cop[ax]))),
            "load_transfer_share" if ax == 1 else "max_load_imbalance": load_share,
            "neural_latency_s": lat, "lost": int(r["lost"].max()),
            "lost_t": float(t[np.argmax(r["lost"] > 0)] - t_push) if r["lost"].max() else None}


def push_limit(direction: str = "fwd", dur: float = 0.2, lo: float = 10.0, hi: float = 160.0, tol: float = 5.0) -> dict:
    """The largest push (N for `dur`) kept without losing the stance (bisection)."""
    trials = []
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        p = push(direction, mid, dur, seconds=4.5)
        trials.append({"N": mid, "lost": p["lost"], "com_peak_mm": p["com_peak_mm"]})
        lo, hi = (mid, hi) if not p["lost"] else (lo, mid)
    return {"direction": direction, "dur_s": dur, "max_kept_N": lo, "first_lost_N": hi,
            "max_kept_impulse_Ns": lo * dur, "trials": trials}


def _arm_forward(t, u0, names, t0=1.0, T=1.5, flex_deg=90.0, side="R"):
    u = u0.copy()
    a = float(np.clip((t - t0) / T, 0.0, 1.0))
    s = a * a * a * (10 - 15 * a + 6 * a * a)                      # minimum jerk
    for j, v in ((f"{side}_shoulder_flex", flex_deg), (f"{side}_shoulder_abd", 0.0), (f"{side}_elbow_flex", 0.0),
                 (f"{side}_forearm_pron", 0.0)):
        i = names.index(j)
        u[i] = u0[i] + s * (np.deg2rad(v) - u0[i])
    return u


def load(kg: float = 1.0, seconds: float = 6.0) -> dict:
    """The right arm raised forward to the horizontal (minimum jerk, 1.5 s), then held; with `kg` at the hand (its
    weight as a force on the hand body at the palm, applied from t = 3 s: a rig standing in for a held weight)."""
    env = make_env()
    names = env.info["actuator_names"]
    hand = env.model.body("RightHand").id
    m = env.model

    def force(t, e):
        if kg and t >= 3.0:                              # at the hand's centre of mass (xfrc_applied's point)
            e.data.xfrc_applied[hand, :3] = (0.0, 0.0, -kg * G)

    r = run(env, seconds, action=lambda t, u0: _arm_forward(t, u0, names), force=force)
    t = r["t"]
    b = env.balance
    pre, arm, held = t < 1.0, (t > 2.7) & (t < 3.0), t > 5.0
    hand_ap = float((r["hand"][-1][:2] - b.anchor[:2]) @ b.fwd[:2])
    # statics: the COP shift the load alone needs (its moment about the ankles over the total weight)
    stat = kg * G * hand_ap / ((b.mass + kg) * G)
    return {"kg": kg, "hand_ap_mm": 1000 * hand_ap,
            "cop_quiet_mm": 1000 * float(r["cop"][pre, 0].mean()), "cop_arm_mm": 1000 * float(r["cop"][arm, 0].mean()),
            "cop_loaded_mm": 1000 * float(r["cop"][held, 0].mean()) if held.any() else None,
            "com_quiet_mm": 1000 * float(r["com"][pre, 0].mean()), "com_loaded_mm": 1000 * float(r["com"][held, 0].mean())
            if held.any() else None, "cop_shift_load_mm": 1000 * float(r["cop"][held, 0].mean() - r["cop"][arm, 0].mean())
            if held.any() else None, "statics_load_mm": 1000 * stat,
            "margin_min_mm": 1000 * float(np.nanmin(r["margin"])), "lost": int(r["lost"].max())}


def los(direction: str = "fwd", deg_per_s: float = 1.0, seconds: float = 25.0) -> dict:
    """Voluntary lean: the ankle targets ramp (dorsiflexion forward / plantarflexion back) until the stance is lost."""
    env = make_env()
    names = env.info["actuator_names"]
    ia = [names.index("R_ankle_plantar"), names.index("L_ankle_plantar")]
    sgn = -1.0 if direction == "fwd" else 1.0

    def act(t, u0):
        u = u0.copy()
        u[ia] = u0[ia] + sgn * np.deg2rad(deg_per_s) * max(0.0, t - 1.0)
        return u

    r = run(env, seconds, action=act)
    heel, toe = foot_length(env)
    fl = toe - heel
    cop = r["cop"][:, 0]
    k = int(np.nanargmax(cop)) if direction == "fwd" else int(np.nanargmin(cop))
    lost_i = int(np.argmax(r["lost"] > 0)) if r["lost"].max() else None
    return {"direction": direction, "lean_deg_per_s": deg_per_s, "cop_extreme_mm": 1000 * float(cop[k]),
            "cop_extreme_fl_from_heel": float((cop[k] - heel) / fl), "cop_quiet_mm": 1000 * float(np.nanmean(cop[:50])),
            "excursion_fl": float(abs(cop[k] - np.nanmean(cop[:50])) / fl),
            "com_at_loss_mm": 1000 * float(r["com"][lost_i, 0]) if lost_i is not None else None,
            "lost": int(r["lost"].max()), "lost_t": float(r["t"][lost_i]) if lost_i is not None else None,
            "fbos_mm": (1000 * np.asarray(env.balance.box)).round(1).tolist()}


def reach(seconds: float = 20.0, bend_deg_per_s: float = 3.0, hip_share: float = 0.7, lean_deg_per_s: float = 1.0
          ) -> dict:
    """Functional Reach Test, scripted: the right arm to the horizontal (1.5 s), then the body leans forward (the ankle
    targets: the standing body's lean command, lean_deg_per_s) while the trunk bends at the hips and the spine
    (bend_deg_per_s; the arm kept horizontal by reducing shoulder flexion with the trunk), until the stance is lost.
    Reach = the hand's forward travel from the arm-raised posture to its furthest point before the loss. (Bending alone,
    the body kept its centre of mass over the feet and the hand advanced 20 mm at 71 deg of hip flexion: people shift
    their centre of pressure ~8.6 cm forward in this test, Moriyama 2022.)"""
    env = make_env()
    names = env.info["actuator_names"]
    hips = [names.index("R_hip_flex"), names.index("L_hip_flex")]
    spine = [names.index(n) for n in ("Spine1_flex", "Spine2_flex", "Chest_flex")]
    ank = [names.index("R_ankle_plantar"), names.index("L_ankle_plantar")]
    sh = names.index("R_shoulder_flex")

    def act(t, u0):
        u = _arm_forward(t, u0, names)
        u[ank] = u0[ank] - np.deg2rad(lean_deg_per_s) * max(0.0, t - 3.0)
        bend = np.deg2rad(bend_deg_per_s) * max(0.0, t - 3.0)
        u[hips] = u0[hips] + hip_share * bend
        lo, hi = env.info["actuator_ranges"][spine, 0], env.info["actuator_ranges"][spine, 1]
        u[spine] = np.clip(u0[spine] + (1 - hip_share) * bend / 3.0, lo, hi)
        u[sh] = u[sh] - bend                      # keep the arm horizontal while the trunk bends
        return u

    r = run(env, seconds, action=act)
    t = r["t"]
    b = env.balance
    ap = (r["hand"][:, :2] - b.anchor[:2]) @ b.fwd[:2]
    i0 = int(np.argmin(np.abs(t - 2.9)))
    lost_i = int(np.argmax(r["lost"] > 0)) if r["lost"].max() else len(t) - 1
    k = int(np.argmax(ap[:lost_i + 1]))
    stature = float(env.scene.body.stature_m)
    hip_deg = float(np.rad2deg(env.data.qpos[env.model.jnt_qposadr[env.model.joint("R_hip_flex").id]]))
    return {"reach_mm": 1000 * float(ap[k] - ap[i0]), "reach_over_height": float((ap[k] - ap[i0]) / stature),
            "cop_excursion_mm": 1000 * float(np.nanmax(r["cop"][:lost_i + 1, 0]) - np.nanmean(r["cop"][:50, 0])),
            "cop_excursion_over_height": float((np.nanmax(r["cop"][:lost_i + 1, 0]) - np.nanmean(r["cop"][:50, 0]))
                                               / stature),
            "hip_flex_at_end_deg": hip_deg, "lost": int(r["lost"].max()), "t_lost": float(t[lost_i])}


COUNTER = {"name": "table", "type": "table", "params": {"width": 1.2, "depth": 0.6, "height": 0.90, "top_thickness": 0.04}}


def _standing_home_cls():
    """skills.reach.Home with the retreat point `back` m behind the counter's edge (Home's own: 0.08 m). Standing, the
    hand turns fingers-down while it lowers, and from 8 cm behind the edge its fingertips came down on the counter
    (69 N; the push toppled the body backward). Otherwise Home's path: up to clear the top, back, down to rest."""
    from hoigenbench.skills import motion as M
    from hoigenbench.skills.reach import (ArmDriver, Home, Reach, commanded, ex, group_members, hand_actuators,
                                          keep_outs, rv)

    class StandingHome(Home):
        def __init__(self, side, *a, back: float = 0.20, **kw):
            super().__init__(side, *a, **kw)
            self.back = float(back)

        def start(self, ctx) -> None:
            s = self.side
            drv = ArmDriver.of(ctx, s)
            drv.claim(self)
            tr = drv.to_wrist(ctx, rebase=True)
            drv.trunk = self.trunk
            names = list(ctx.info["actuator_names"])
            init = np.asarray(ctx.info["init_targets"], float)
            self.rest_names = [n for n in group_members(ctx.info, f"{s}_arm") + (group_members(ctx.info, "trunk")
                               if self.trunk else []) if n in ctx.cmd.index]
            self.q_rest = {n: float(init[names.index(n)]) for n in self.rest_names}
            drv.q_nom = None
            drv.keep_out = keep_outs(ctx, s)
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            tgt = ctx.cmd.targets.copy()
            for n, v in self.q_rest.items():
                tgt[ctx.cmd.index[n]] = v
            kin.set_commanded(tgt)
            w = kin.wrist(s)
            p_rest, R_rest = np.asarray(w.p, float), np.asarray(w.R, float)
            p0, R0 = tr.p_end.copy(), tr.R_end.copy()
            T = float(self.T) if self.T else M.reach_duration(float(np.linalg.norm(p_rest - p0)))
            t0, tz, edge_y = ctx.t, ctx.scene.table_z, Reach._edge_y(ctx)
            z_clear = max(p0[2] + self.lift, tz + self.clear_z + 0.04)
            tr.add(t0, 0.3 * T, p=np.array([p0[0], p0[1], z_clear]), label="home_up")
            via = np.array([p0[0] + 0.3 * (p_rest[0] - p0[0]), edge_y - self.back, z_clear])
            tr.add(t0 + 0.15 * T, 0.45 * T, p=via, R=ex(0.5 * rv(R_rest @ R0.T)) @ R0, label="home_back")
            self.t_end = tr.add(t0 + 0.45 * T, 0.55 * T, p=p_rest, R=R_rest, label="home_down")
            self.t_nom = t0 + 0.45 * T
            self.t_expected_end = self.t_end + self.settle_T
            self.t0 = t0
            self.hand_names = hand_actuators(ctx, s)
            self.q_h0 = commanded(ctx, self.hand_names)
            hm = ctx.hands.get(s) if ctx.hands else None
            try:
                rel = hm.relaxed() if hm is not None else None
            except NotImplementedError:
                rel = None
            self.q_h1 = {n: float(rel[n]) if rel and n in rel else float(init[names.index(n)]) for n in self.hand_names}
            self.q_settle0 = None
    return StandingHome


def plan_counter(ctx, ex_ref: dict, cfg: dict):
    """A standing person's pick-up at a counter with the library's skills (hoigenbench/skills; the shapes and step
    order of hoigenbench/agents/adl/harness/b1_harness.plan_cup / plan_bottle): reach (arm only by default: the seated
    plans' unbounded trunk-assisted reach bent this body ~60 deg and it fell; a bounded trunk stalled the hand behind the
    counter edge), wrap grasp, hold, lift `lift_dz`, hold it up `hold_s`, put it down where it was, release, home.
    cfg["obj"]: "bottle" (default: the drink_water bottle, wrapped at h = 0.11 m, thumb on the body) or "cup"."""
    from hoigenbench.agents.adl.harness import b1_harness as B1
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.reach import Home, Reach
    from hoigenbench.skills.transport import Lift, Place
    O, S = cfg.get("obj", "bottle"), "R"
    StandingHome = _standing_home_cls()
    ob = ctx.scene.obj(O)
    if O == "cup":
        wrap, h = B1.cup_shape(ctx, cfg, O)
    else:
        h = cfg.get("h", 0.11)
        wrap = ctx.hands[S].shape("wrap", radius=ob.radius_at(h), obj=ob, thumb="body", **cfg.get("shape", {}))
    # an OBLIQUE wrap: the library's wrap goals keep the hand's long axis level (a seated person's reach); standing at a
    # 0.90 m counter the forearm slopes down ~50 deg and no arm posture (nor a trunk lean <= 24 deg) reaches them (IK
    # 41-260 mm short, clavicle depression and wrist deviation at their limits). Tilted about the horizontal axis
    # through the grasp centre, across the approach (fingers down), they are reached exactly with the arm alone
    # (bottle 25 deg, cup 40 deg: <= 1.9 mm): what people do at a counter.
    tilt = float(cfg.get("tilt_deg", 40.0 if O == "cup" else 25.0))

    def tilted(c, az_g):
        from scipy.spatial.transform import Rotation
        from hoigenbench.skills.kin import Pose
        o_ = c.scene.obj(O)
        c0 = np.array([o_.pos[0], o_.pos[1], o_.pos[2] + h])
        out = []
        for az, g in az_g:
            dv = np.asarray(g.p, float) - c0
            dv[2] = 0.0
            t_ = np.cross([0.0, 0.0, 1.0], dv / max(np.linalg.norm(dv), 1e-9))
            Rt = Rotation.from_rotvec(np.radians(-tilt) * t_).as_matrix()
            out.append((az, Pose(c0 + Rt @ (np.asarray(g.p, float) - c0), Rt @ np.asarray(g.R, float))))
        return out
    goal = (lambda c: tilted(c, [(cfg["az"], wrap.wrist_for(c.scene.obj(O), region=(h, cfg["az"])))])[0][1]) \
        if cfg.get("az") is not None else (lambda c: tilted(c, wrap.candidates(c.scene.obj(O), h=h)))
    spot = ob.pos[:2].copy()
    st = lambda name: ex_ref["ex"].state[name].status
    trunk = bool(cfg.get("trunk", False))

    class StandingReach(Reach):
        # trunk lean bounded per spinal joint (flexion up to trunk_flex_deg, a little rotation and side bend); the
        # seated plans' unbounded trunk bent this body ~60 deg and it fell
        TRUNK_BOX_DEG = {"flex": (-1.0, cfg.get("trunk_flex_deg", 8.0)), "rot": (-6.0, 6.0), "lat": (-3.0, 3.0)}

    reach_kw = dict(size=2 * ob.radius_at(h), trunk=trunk, obj=O, standoff=cfg.get("standoff", 0.05),
                    forearm_clear=cfg.get("forearm_clear", 0.006), approach_up=0.02, thumb_open_deg=20.0)
    reach_kw.update(cfg.get("reach", {}))
    return Plan(
        Step("reach", StandingReach(S, goal=goal, shape=wrap, **reach_kw), lane=S),
        Step("grasp", WrapGrasp(S, O, wrap, **cfg.get("grasp", {})), lane=S, after="reach", overlap_s=0.2),
        Step("hold", Hold(S, O, wrap, mass_kg=ob.mass, **cfg.get("hold", {})), lane=f"{S}_hand", after="grasp",
             until=lambda c: st("place") == "done"),
        Step("lift", Lift(S, O, dz=cfg.get("lift_dz", 0.10), T=cfg.get("lift_T", 0.9), trunk=trunk), lane=S,
             after="grasp"),
        Step("place", Place(S, O, spot_xy=spot, T=cfg.get("place_T", 1.0), trunk=trunk, **cfg.get("place", {})),
             lane=S, after="lift", when=lambda c: (ex_ref["ex"].state["lift"].t_end is not None and
                                                   c.t >= ex_ref["ex"].state["lift"].t_end + cfg.get("hold_s", 1.0))),
        Step("release", Release(S, O, wrap, **cfg.get("release", {})), lane=S, after="place",
             when=lambda c: st("hold") in ("done", "failed", "skipped")),
        Step("home", StandingHome(S, trunk=trunk, back=cfg.get("home_back", 0.20), clear_z=cfg.get("home_clear", 0.12)),
             lane=S, after="release", overlap_s=0.2),
    ), {"spot": spot.tolist(), "wrap": wrap}


READY_DEG = ({"R_elbow_flex": 100.0}, {"R_shoulder_flex": 15.0, "R_elbow_flex": 80.0})   # two minimum-jerk phases


def demo(seed: int = 0, out: Path | None = None, obj: str = "bottle", obj_xy=(0.13, 0.16), feet_xy=(0.0, -0.33),
         max_t: float = 14.0, keyframes=(0.0, 2.0, 3.5, 5.0, 7.0, 9.0), cfg: dict | None = None,
         ready_T: float = 0.6) -> dict:
    """The standing body at a counter (0.90 m) reaches to the drink_water cup, wraps it, lifts it 10 cm, carries and
    places it, releases and homes: the B1 harness's cup plan (hoigenbench/agents/adl/harness/b1_harness.plan_cup) run through the
    PlanExecutor, unassisted (assist off), with the classified audit (hoigenbench.skills.audit.audit_run). Keyframes are
    skin renders: saved locally under <out>, never published (SMPL-X licence)."""
    import os
    from hoigenbench.agents.adl.harness import b1_harness as B1
    from hoigenbench.agents.adl.harness.b1_standin import install
    from hoigenbench.sim.env import Env, SimulationError
    from hoigenbench.skills.audit import audit_run
    from hoigenbench.skills.context import SkillContext
    from hoigenbench.skills.executor import Plan, PlanExecutor, StepState
    from hoigenbench.tasks import load_task
    out = Path(out) if out is not None else OUT / "demo" / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    cup = next(dict(o) for o in load_task("drink_water").spec["scene"]["objects"] if o["name"] == obj)
    if obj == "bottle":       # empty (no water particles): the light object
        cup["params"] = {**cup.get("params", {}), "fill_count": 0}
    rng = np.random.default_rng(1000 + int(seed))
    cup["on_table"] = [float(obj_xy[0] + rng.uniform(-0.01, 0.01)), float(obj_xy[1] + rng.uniform(-0.01, 0.01))]
    spec = task_spec(objects=[cup], furniture=[COUNTER], duration=max_t + 2, feet_xy=feet_xy)
    spec["assist"] = False
    env = Env(_Task(spec), workdir=out)
    env.stance_end = False
    m, d = env.model, env.data
    aud = audit_run(m, env)
    obs = env.reset()
    info = env.info
    # ready: the hanging hand is just under the counter's edge; a person lifts it before reaching over (the library's
    # Reach plans its rise from a hand on the lap, well behind a table edge: from here its fingers struck the counter's
    # edge and the push on it toppled the body backward). Elbow first (the hand rises close to the body), then the
    # shoulder brings the forearm level over the counter. Minimum-jerk targets, ready_T s per phase.
    names = info["actuator_names"]
    u = np.asarray(obs["targets"], float).copy()
    for phase in (READY_DEG if ready_T else ()):
        u0 = u.copy()
        u1 = u.copy()
        for j, v in phase.items():
            u1[names.index(j)] = np.deg2rad(v)
        n = int(round(ready_T * env.control_hz))
        for k in range(n):
            a = (k + 1) / n
            sm = a * a * a * (10 - 15 * a + 6 * a * a)
            obs = env.step(u0 + sm * (u1 - u0))
        u = u1
    scene, kin, hands, _ = install(info, obs)
    B1.patch_executor(info)
    ctx = SkillContext(info=info, scene=scene, kin=kin, hands=hands, dt=1.0 / float(info["control_hz"]))
    ex_ref: dict = {}
    ex = PlanExecutor(info, Plan(), ctx=ctx)
    ex_ref["ex"] = ex
    ctx.obs, ctx.t = obs, float(obs["t"])
    plan, pinfo = plan_counter(ctx, ex_ref, {"obj": obj, **dict(cfg or {})})
    ex.plan = plan
    ex.state = {s.name: StepState() for s in plan.steps}
    ctx.cmd.targets[:] = np.asarray(obs["targets"], float)
    ctx.cmd.stiffness[:] = np.asarray(obs["stiffness"], float)
    ctx.cmd.grip[:] = np.asarray(obs["grip"], float)
    O = info["object_names"]
    ci = O.index(obj)
    L = info["link_names"]
    body_links = set(L)
    rows = {k: [] for k in ("t", "cup", "com", "cop", "margin", "lost", "hand_cup_N", "other_cup_N", "cup_table_N",
                            "ik_err", "wrist", "wrist_cmd", "body_table_N")}
    ren = None
    kf = sorted(keyframes)
    if kf:
        os.environ.setdefault("MUJOCO_GL", "egl")
        try:
            from hoigenbench.report.render import Renderer
            ren = Renderer(m, 960, 720)
            cam = ren.free_camera(azimuth=-120.0, elevation=-15.0, distance=2.4, lookat=(0.0, -0.15, 0.85))
            cam2 = ren.free_camera(azimuth=-160.0, elevation=-30.0, distance=0.9,
                                   lookat=(cup["on_table"][0], cup["on_table"][1], 1.0))
        except Exception as e:                     # no GL: keyframes skipped
            ren, kf = None, []
            print("keyframes skipped:", e)

    def shot(t):
        import imageio.v2 as imageio
        img = np.concatenate([ren.render(d, cam), ren.render(d, cam2)], axis=1)
        imageio.imwrite(out / f"keyframe_{t:05.2f}.png", img)

    def record(o):
        rows["t"].append(float(o["t"]))
        rows["cup"].append(np.asarray(o["obj_pos"][ci], float).copy())
        e = o["extra"]
        for k in ("com", "cop", "margin", "lost"):
            rows[k].append(e[f"stance_{k}"])
        hc = oc = ct = bt = 0.0
        for c in o["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                f = float(c["force"])
                if b == "table" and a in body_links:
                    bt += f
                if b == obj and a.startswith("RightHand"):
                    hc += f
                elif b == obj and a in body_links:
                    oc += f
                if a == obj and b == "table":
                    ct += f
        drv = ctx.blackboard.get("arm_R")
        ik = getattr(drv, "ik", None) if drv is not None else None
        rows["ik_err"].append([getattr(ik, "pos_err_m", np.nan), getattr(ik, "rot_err_rad", np.nan)] if ik is not None
                              else [np.nan, np.nan])
        rows["wrist"].append(np.asarray(o["link_pos"][L.index("RightHand")], float).copy())
        wc = getattr(drv, "wrist_cmd", None) if drv is not None else None
        rows["wrist_cmd"].append(np.asarray(wc[0], float).copy() if wc is not None else np.full(3, np.nan))
        rows["body_table_N"].append(bt)
        rows["hand_cup_N"].append(hc)
        rows["other_cup_N"].append(oc)
        rows["cup_table_N"].append(ct)

    record(obs)
    if kf and kf[0] <= 0.0:
        shot(0.0)
        kf.pop(0)
    err, done_at = None, None
    try:
        while True:
            a = ex.tick(obs)
            if a is None:
                if done_at is None:
                    done_at = float(obs["t"])
                    hold = {"targets": env.targets.copy(), "stiffness": env.stiffness.copy(), "grip": env.grip.copy()}
                if obs["t"] >= done_at + 0.5:
                    break
                a = hold
            obs = env.step(a)
            record(obs)
            if kf and obs["t"] >= kf[0]:
                shot(kf.pop(0))
            if obs["t"] > max_t:
                err = f"plan did not finish by t = {max_t} s"
                break
    except SimulationError as e:
        err = f"SimulationError: {e}"
    if ren is not None:
        shot(float(obs["t"]))
    R = {k: np.asarray(v, float) for k, v in rows.items()}
    z0 = R["cup"][0, 2]
    steps = {k: v.status for k, v in ex.state.items()}
    lifted = R["cup"][:, 2] - z0
    held = (R["hand_cup_N"] > 0.5) & (R["cup_table_N"] < 0.05)
    res = {"seed": seed, "obj": obj, "obj_xy": cup["on_table"], "mass_kg": float(m.body_subtreemass[
        m.body(env.scene.parts[-1].object_frames[obj]).id]), "steps": steps, "error": err, "t_end": float(R["t"][-1]),
           "lift_max_mm": 1000 * float(lifted.max()), "airborne_s": float(held.sum() / env.control_hz),
           "obj_final_xy": R["cup"][-1, :2].tolist(), "obj_tilt_final_deg": None,
           "other_link_on_cup_max_N": float(R["other_cup_N"].max()),
           "ik_err_end_reach_mm": None, "events": {k: [v.t_start, v.t_end] for k, v in ex.state.items()},
           "stance": {"lost": int(R["lost"].max()), "margin_min_mm": 1000 * float(np.nanmin(R["margin"])),
                      "com_ap_range_mm": (1000 * np.array([R["com"][:, 0].min(), R["com"][:, 0].max()])).tolist(),
                      "cop_ap_range_mm": (1000 * np.array([np.nanmin(R["cop"][:, 0]), np.nanmax(R["cop"][:, 0])])).tolist()},
           "audit": {"ok": bool(aud.get("ok")), "violations": [str(v) for v in aud.get("violations", [])][:10],
                     "classified": {k: v for k, v in aud.items() if k not in ("violations",) and
                                    isinstance(v, (int, float, str, bool))}}}
    q = d.xquat[m.body(env.scene.parts[-1].object_frames[obj]).id]
    res["obj_tilt_final_deg"] = float(np.degrees(2 * np.arccos(min(1.0, np.hypot(q[0], q[3])))))
    np.savez(out / "trace.npz", **R)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    return res


SCENARIOS = {
    "quiet": lambda: {"quiet": quiet()},
    "sway": lambda: {"sway": [sway(s) for s in (0, 1, 2)]},
    "push": lambda: {"push": [push(d, n) for d, n in (("fwd", 25.0), ("back", 25.0), ("right", 40.0))],
                     "push_limit": [push_limit(d) for d in ("fwd", "back")]},
    "load": lambda: {"load": [load(0.0), load(1.0)]},
    "los": lambda: {"los": [los("fwd"), los("back")]},
    "reach": lambda: {"reach": reach()},
}


def _job(name):
    t0 = time.time()
    res = SCENARIOS[name]()
    res["_time_s"] = {name: round(time.time() - t0, 1)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default=",".join(SCENARIOS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--impedance", default=None, help="body impedance option for every scenario (v4)")
    a = ap.parse_args(argv)
    global DEFAULT_IMPEDANCE
    DEFAULT_IMPEDANCE = a.impedance
    names = [n for n in a.only.split(",") if n]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "standing.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.jobs) as pool:
            parts = pool.map(_job, names)
    else:
        parts = [_job(n) for n in names]
    for p in parts:
        t = p.pop("_time_s")
        res.update(p)
        res.setdefault("_time_s", {}).update(t)
    res["refs"] = REFS
    path.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "refs"}, indent=1, default=float)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
