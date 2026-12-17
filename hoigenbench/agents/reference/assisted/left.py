"""Assisted reference controller, LEFT HAND / BOTTLE phases (drink_water, assist mode).

A validation tool (hoigenbench.sim.assist): the body reaches and forms the grasp with its own fingers; once the
assist holds the bottle it follows the left hand rigidly, so every later bottle pose is planned as a hand pose:
hand = bottle x inv(hand->bottle offset captured from obs right after the grasp).

Phase generators (each takes the policy instance `pol`, a subclass of drink_water_scripted.Policy, and yields
actions):
  grasp_lift(pol)            reach, cylindrical grasp (rubric cyl(L, bottle)), lift >= 3 cm
  present(pol, p, axis, T)   carry the bottle to base position p with its axis along `axis` and hold it there
  pour(pol, ...)             mouth over the cup from the -x side, tilt until the target count is out, tilt back
  set_down(pol, p_xy)        lower the bottle upright onto the table (still grasped), stop at first contact
  hold_bottle(pol, T)        keep it there (re-screw by the right hand)
  release_home(pol)          open the hand, back off, return the left hand to its t=0 pose

Status (2026-11-08): grasp E3 6.7 s / E4 7.8 s (scripted reach, grasp
lean 0.15/0.08), upright presentation at (-0.02, 0, 0.78) tilted 60 deg held to < 1 mm for 30 s, pour lean in after
cap_off, pour 79 % fill / 0.1-2.7 % spill (splash varies run to run), set-down E11, represent (lean out), final
set-down, release, home (1 mm). Integration: left_schedule(pol, ...) with until-callables (cap_on_table, cup_grasped,
cup_released, cap_seated; Sustained). Open: smooth reach (M6 1.70, LDLJ -12.7); grasp needs the 0.15/0.08 lean.

Demo: `class Policy` runs them from t=0 (cap scaffolded off for the pour):
    .venv/bin/python -m hoigenbench.agents.reference.assisted.left results/assist_dev/left/demo
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from hoigenbench.agents.reference.drink_water_scripted import (ARM, CYL_CLOSE, CYL_FCLOSE, CYL_MID, CYL_OPEN,
                                                                CYL_SHAPE, GRIPS, L_CYL_AX, L_CYL_C, fingers, thumb,
                                                                frame_from, minjerk, quat_wxyz_to_R, spine_lean)
from hoigenbench.agents.reference.drink_water_scripted import Policy as ScriptedPolicy
from hoigenbench.agents.reference import grasps as G

D = math.radians
L_ARM = [f"L_{j}" for j in ARM]
# bottle IK: no clavicle (protraction/elevation drove the clavicle into the neck: Neck1-LeftShoulder contact ~900 N)
L_ARM_NC = [j for j in L_ARM if "clav" not in j]
L_GRIPS = list(GRIPS[5:])


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def ik(kin, tasks, joints, q_nom=None, w_nom=1e-3, iters=300, tol=1e-5, damping=1e-4, step=0.15):
    """Damped least squares on kin (drink_water_scripted.Kin) with three task kinds:
    ("pos", body, local_point, target_world, w), ("rot", body, R_world, w), ("axis", body, a_local, a_world, w)
    (the body's direction a_local -> a_world; the twist about it is free). Returns (pos_err_m, axis_err_rad):
    the largest position error and the largest axis/rotation error."""
    m, d = kin.m, kin.d
    ids = np.array([kin.idx[j] for j in joints])
    qa, da = kin.qadr[ids], kin.dadr[ids]
    lo = np.maximum(kin.jlo[ids], kin.lo[ids])
    hi = np.minimum(kin.jhi[ids], kin.hi[ids])
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    q_nom = None if q_nom is None else np.asarray(q_nom, float)
    n = len(joints)
    for it in range(iters + 1):
        rows, es, perr, aerr = [], [], 0.0, 0.0
        for t in tasks:
            kind = t[0]
            b = m.body(t[1]).id
            R = d.xmat[b].reshape(3, 3)
            if kind == "pos":
                _, _, loc, tgt, w = t
                p = d.xpos[b] + R @ np.asarray(loc, float)
                e = np.asarray(tgt, float) - p
                mujoco.mj_jac(m, d, jacp, None, p, b)
                rows.append(w * jacp[:, da])
                perr = max(perr, float(np.linalg.norm(e)))
            elif kind == "rot":
                _, _, Rt, w = t
                e = Rot.from_matrix(Rt @ R.T).as_rotvec()
                mujoco.mj_jacBody(m, d, None, jacr, b)
                rows.append(w * jacr[:, da])
                aerr = max(aerr, float(np.linalg.norm(e)))
            else:
                _, _, al, aw, w = t
                a = R @ np.asarray(al, float)
                aw = np.asarray(aw, float) / np.linalg.norm(aw)
                e = aw - a
                mujoco.mj_jacBody(m, d, None, jacr, b)
                rows.append(w * (-skew(a) @ jacr[:, da]))
                aerr = max(aerr, float(math.acos(max(-1.0, min(1.0, float(a @ aw))))))
            es.append(w * e)
        if it == iters or (perr < tol and aerr < tol * 10):
            break
        J = np.vstack(rows)
        e = np.concatenate(es)
        q = d.qpos[qa].copy()
        H = J.T @ J + damping * np.eye(n)
        g = J.T @ e
        if q_nom is not None:
            H += w_nom * np.eye(n)
            g += w_nom * (q_nom - q)
        dq = np.clip(np.linalg.solve(H, g), -step, step)
        d.qpos[qa] = np.clip(q + dq, lo, hi)
        kin.fk()
    return perr, aerr


# ---- policy base: bookkeeping shared by the phases -------------------------------------------------------------------
SPINE = ["Spine1_flex", "Spine2_flex"]
PRESENT_P = (-0.02, 0.00, 0.78)          # presentation for (un)screwing: base (x, y; z 0.76 -> 0.78: at 0.76
#                                          the 60 deg tilted base rim touches the table top) ...
PRESENT_AXIS = (0.6124, -0.6124, 0.5)    # ... tilted 60 deg toward azimuth -45 deg (quat wxyz 0.866, 0.354, 0.354, 0)
CUP_XY = (0.13, 0.22)
# Left-arm posture (rad) that the reach's IK starts from and is regularised toward while the left arm is still at its
# initial targets: the initial pose's left arm before 2026-11-09 (LeftPolicy.solve, reach_nom). drink_water_scripted's
# IK seeds and regularises from the commanded pose, so the reach was path dependent: with the 2026-11-09 rest pose
# (flatter resting fingers; the hand ~10 mm lower, the elbow ~3 deg straighter) every later reach solution moved
# ~1 deg, the forearm met the table differently, the palm arrived 7 mm off and the bottle went over (4 of 4 runs).
L_ARM_REST_NOM = {"L_clav_elev": 0.0, "L_clav_prot": 0.0, "L_shoulder_flex": 0.042796, "L_shoulder_abd": 0.287084,
                  "L_shoulder_rot": 0.647115, "L_elbow_flex": 1.219444, "L_forearm_pron": 0.549742,
                  "L_wrist_flex": -0.655537, "L_wrist_dev": 0.061665}


def catmull(qs, s):
    """Catmull-Rom spline through the rows of qs at parameter s in [0, len(qs) - 1]."""
    n = len(qs)
    s = min(max(s, 0.0), n - 1.0)
    i = min(int(s), n - 2)
    u = s - i
    p0, p1, p2, p3 = qs[max(i - 1, 0)], qs[i], qs[i + 1], qs[min(i + 2, n - 1)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)


class LeftPolicy(ScriptedPolicy):
    """drink_water_scripted.Policy + the left-hand state the phases share. `run()` is the demo script; other
    developers call the phase generators from their own script with this class (or a subclass) as `pol`."""

    def __init__(self, info: dict, **kw):
        super().__init__(info)
        P = dict(grasp_z=0.045, grasp_az=25.0, press=0.014, grip_close=0.3, grip_hold=0.1, grip_hold_thumb=0.9, reach_T=2.4, smooth_reach=False, thumb_close=(0, 35, 40, 40, 30), lean1=0.15, lean2=0.08, no_clav=False, live_trunk=True, pre_off=0.05, pre_up=0.04, via_z=0.09, reach_dz=0.018, via=None, reach_fingers_up=True,
                 lift=0.05, lift_T=1.0, present_p=PRESENT_P, present_axis=PRESENT_AXIS, present_T=1.6,
                 present_hold=3.0, pour_dz=0.03, pour_back=0.01, theta_max=130.0, pour_rate=10.0, pour_lead=40,
                 fill=0.75, pour_timeout=8.0, set_xy=(-0.06, 0.14), final_xy=(-0.07, 0.10), rescrew_hold=3.0, hold_stiff=None, present_lean=None, pour_lean=(0.25, 0.15), home_trunk=False, lock_rot=True, raise_after_cap=0.04, present_q=None,
                 grasp_lib=False, grasp_type=1, grasp_h=0.045, grasp_r=0.034, grasp_standoff=0.07, grasp_in=0.004,
                 grasp_squeeze=0.25, grasp_tsq=0.10, grasp_close_T=(0.5, 0.5, 0.3), grasp_press=0.0,
                 grasp_stop_palm=False, grasp_thumb_flat=True, lift_pause=None,
                 grasp_thumb=None, pour_aim=True, aim_gain=0.3, aim_every=6, aim_max=0.05, aim_gate=0.008,
                 aim_lead=0.0, aim_stall_max=1.0, pour_bias=None,
                 thumb_shape=(-28, 22, 24, -10, 0), grasp_cx=None, thumb_hold=(5, 38, 50, 40, 20), thumb_hold_T=1.0, grip_close_thumb=0.8, via_in=0.03, close_T_scale=1.0, aim_keepout=False, keep_margin=0.006, keep_max=0.02,
                 keep_links=("RightHandThumb2", "RightHandThumb3"), via_overlap=True,
                 mo_h=0.05, mo_press=0.015, mo_thumb="natural", mo_T=1.8, mo_close_T=0.6, mo_hold_T=1.5,
                 mo_close_dist=None, mo_seat_N=3.0, mo_rise=(0.0, -0.02, 0.05), mo_stiff=1.4, mo_edge_dz=0.02,
                 rescrew_gain=0.4, rescrew_gain_a=0.25, rescrew_stiff=1.5, final_fast=True, mo_a_close=1.0, mo_squeeze=0.0, mo_fclose=False, grasp_variant=None, setdown_check=True, final_carry_slow=False,
                 final_level=True, final_lean=(0.10, 0.05), final_tilt_max=5.0, final_level_retry=True,
                 grasp_thumb_mode="legacy", grasp_tilt=None, thumb_via=None, thumb_after=False, bottle_inline=True, thumb_unwrap=None)
        P.update(kw)
        if P.get("bottle_inline"):
            # grasps.VARIANTS["bottle_inline_L"]: the thumb round the side, in line with the index
            # (not over the top of the body); keys given explicitly still win
            V = G.VARIANTS["bottle_inline_L"]
            rec = dict(thumb_via=V["thumb_via_deg"], thumb_shape=V["shape"]["thumb_pre_deg"],
                       thumb_close=V["shape"]["thumb_close_deg"], thumb_hold=V["thumb_hold_deg"],
                       grasp_cx=V["place"]["cx"], press=V["place"]["press"], lean1=V["lean1"],
                       thumb_unwrap=V["thumb_unwrap_deg"])
            P.update({k_: v for k_, v in rec.items() if k_ not in kw})
        self.P = P
        self.off = None                  # (p, R): bottle base frame in the LeftHand frame, once the assist holds it
        self.q_init = self.tgt.copy()    # t = 0 targets (home)
        self.pour_log = {}

    # -- observation helpers
    def hand_pose(self):
        i = self.links.index("LeftHand")
        return self.obs["link_pos"][i].copy(), quat_wxyz_to_R(self.obs["link_quat"][i])

    def held(self) -> bool:
        return self.obs["extra"].get("assist_bottle", 0.0) == 1.0

    def capture(self):
        """Hand -> bottle offset from the current obs (call while the assist holds the bottle)."""
        ph, Rh = self.hand_pose()
        pb, Rb = self.op("bottle")
        self.off = (Rh.T @ (pb - ph), Rh.T @ Rb)
        return self.off

    def bottle_tasks(self, p, axis, local=(0.0, 0.0, 0.0), w_axis=1.0):
        """IK tasks putting the bottle point `local` (bottle frame) at p with the bottle axis along `axis`."""
        op, oR = self.off
        return [("pos", "LeftHand", op + oR @ np.asarray(local, float), p, 1.0),
                ("axis", "LeftHand", oR[:, 2], axis, w_axis)]

    def seed_cmd(self):
        """Private model at the commanded pose (base/trunk from the live state)."""
        k = self.kin
        k.sync(self.obs["mj_qpos"])
        live = ("Spine", "Neck", "Head") if self.P.get("live_trunk") else ()
        k.set_joints({n: self.tgt[self.idx[n]] for n in self.names
                      if k.qadr[self.idx[n]] >= 0 and not n.startswith(live or ("\0",))})
        return k.d.qpos.copy()

    def solve(self, side, tasks, extra_joints=(), q_nom_w=1e-3):
        """drink_water_scripted's IK (arm from the commanded pose), on the live trunk and without the clavicle when
        the integration conventions are on. While the left arm is still at its initial targets, the IK starts from
        and is regularised toward L_ARM_REST_NOM instead (P reach_nom, default on), so the reach does not depend on
        the initial pose's arm angles."""
        if side == "L" and self.P.get("reach_nom", self.c000) and hasattr(self, "q_init"):   # c000's rest arm
            ia = [self.idx[f"L_{j}"] for j in ARM]
            if np.allclose(self.tgt[ia], self.q_init[ia], rtol=0.0, atol=1e-9):
                saved = self.tgt.copy()
                self.tgt[ia] = [L_ARM_REST_NOM[f"L_{j}"] for j in ARM]
                try:
                    return self._solve(side, tasks, extra_joints, q_nom_w)
                finally:
                    self.tgt[:] = saved
        return self._solve(side, tasks, extra_joints, q_nom_w)

    def _solve(self, side, tasks, extra_joints=(), q_nom_w=1e-3):
        if not self.P.get("no_clav"):
            return super().solve(side, tasks, extra_joints, q_nom_w)
        joints = [f"{side}_{j}" for j in ARM if not j.startswith("clav")] + list(extra_joints)
        conv = [t if t[0] == "rot" else ("pos", *t) for t in tasks]
        q, pe, ae, _ = self.ik_from(conv, joints, w_nom=q_nom_w)
        return {j: q[self.idx[j]] for j in joints}, pe

    def ik_from(self, tasks, joints, q_seed=None, q_nom=None, w_nom=1e-3, iters=300):
        """IK from q_seed (full kin qpos; default: the commanded pose). Returns (target vector, pos_err, axis_err,
        kin qpos)."""
        k = self.kin
        k.d.qpos[:] = self.seed_cmd() if q_seed is None else q_seed
        k.fk()
        qn = k.get(joints) if q_nom is None else q_nom
        pe, ae = ik(k, tasks, joints, q_nom=qn, w_nom=w_nom, iters=iters)
        return self.vec(dict(zip(joints, k.get(joints)))), pe, ae, k.d.qpos.copy()

    def path(self, qs, T, until=None, stiff=None, grip=None):
        """Min-jerk timing along a Catmull-Rom spline through target vectors qs (qs[0] = the current targets)."""
        qs = [np.asarray(q, float) for q in qs]
        s0, g0 = self.stiff.copy(), self.grip.copy()
        s1 = s0 if stiff is None else self.chan(stiff, ("trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs"), s0)
        g1 = g0 if grip is None else self.chan(grip, GRIPS, g0)
        n = max(1, int(round(T * self.hz)))
        for k in range(1, n + 1):
            s = minjerk(k / n)
            self.tgt = catmull(qs, s * (len(qs) - 1))
            self.stiff = s0 + s * (s1 - s0)
            self.grip = g0 + s * (g1 - g0)
            yield self.action()
            if until is not None and until():
                return True
        return False

    def run(self):
        yield from grasp_lift(self)
        yield from present(self)


def hold_grip(P):
    """Grip efforts while the assist holds the bottle: light fingers (0.1), firm thumb (0.8). At 0.4 / 0.08 the fingers
    pulled the bottle through the compliant weld into a limp thumb and held its CMC / MCP past their limits for the
    whole hold (with water: 87.96, C1 4.0)."""
    return {k: (P["grip_hold_thumb"] if k == "L_thumb" else P["grip_hold"]) for k in L_GRIPS}


def lfing(d):
    return {f"L_{k}": v for k, v in d.items()}


# ---- phase 1: reach, cylindrical grasp, lift ------------------------------------------------------------------------
def grasp_lift(pol: LeftPolicy):
    if pol.P.get("fluid_reach"):            # (opt-in) the scripted reach as overlapping submovements
        from hoigenbench.agents.reference.assisted import fluid as FL
        yield from FL.grasp_lift_fluid(pol)
        return
    if pol.P.get("smooth_reach") == "motion":
        yield from grasp_lift_motion(pol)
        return
    if pol.P.get("grasp_lib"):
        yield from grasp_lift_lib(pol)
        return
    yield from grasp_lift_scripted(pol)


def grasp_lift_motion(pol: LeftPolicy):
    """Reach-to-grasp as ONE coarticulated movement (motion.plan_reach_to_grasp, its validated left-bottle
    settings): a minimum-jerk transport out of the lap (rise via, fingers-up mid frame, table-edge clearance) with the
    hand opening to the maximum aperture and closing over the deceleration, the arm pressing mo_press past the contact
    pose, then a short hold (palm on: E3), the assist catch, and the usual settle / thumb_hold / lift. The scripted
    reach (retract-rise-over-down-in, then a 2.7 s close) gave L->bottle path ratio 1.70 and LDLJ -12.7 (M6 / M7)."""
    from hoigenbench.agents.reference import motion as M
    P = pol.P
    z_T = pol.C["table"]["z_top"]
    bp, bR = pol.op("bottle")
    ap = G.approach(1, "L", bR[:, 2], bp, P["grasp_r"], region=(P["mo_h"], P["grasp_az"] + 180.0), standoff=0.04,
                    press=P["mo_press"])
    syn = M.HandSynergy.from_grasp(1, "L", P["grasp_r"], thumb=P["mo_thumb"], squeeze_max=P["mo_squeeze"])
    lean = spine_lean(pol, pol.q_init[pol.idx["Spine1_flex"]] + P["lean1"], P["lean2"])
    R_up = frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0])      # fingers up, palm medial
    pol.phase = "L_reach"
    plan = M.plan_reach_to_grasp(
        pol, "L", ap, syn, size=2 * P["grasp_r"], T=P["mo_T"], close_T=P["mo_close_T"], hold_T=P["mo_hold_T"],
        a_close=P["mo_a_close"],
        lift=0.06, extra=lean, extra_win=(0.0, 0.8), grip={k: P["grip_close"] for k in L_GRIPS},
        clear_boxes=[(-0.6, 0.6, -0.02, 0.05, z_T + P["mo_edge_dz"])], R_mid=R_up, r_mid_at=0.25,
        vias=[pol.lp("LeftHand") + np.asarray(P["mo_rise"], float)], clear_from=0.15, close_dist=P["mo_close_dist"])
    pol.log.append((pol.obs["t"], "L_motion_plan", {k: v for k, v in plan.info.items()
                                                   if isinstance(v, (int, float, str, bool))}))
    # palm-first: the transport aims 15 mm past contact, the close starts when the palm touches (> 3 N)
    palm = lambda: pol.hand_forces("L", "bottle").get("LeftHand", 0.0) > P["mo_seat_N"]
    yield from M.play(pol, plan, home=True, stiff={"L_arm": P["mo_stiff"]}, contact=palm, contact_freeze=False)
    if P["mo_fclose"]:
        # finish the wrap with the scripted over-closure (the synergy's contact shape left a 227 deg azimuth gap)
        yield from pol.move(CYL_FCLOSE, 0.3, side="L")
        yield from pol.move(CYL_CLOSE if P["thumb_close"] is None else thumb(*P["thumb_close"]), 0.3, side="L")
    for _ in range(60):
        if pol.held():
            break
        yield pol.action()
    pol.phase = "L_settle"
    p, Rh = pol.hand_pose()
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), p, 1.0), ("rot", "LeftHand", Rh, 0.3)])
    yield from pol.move(sol, 0.3, grip=hold_grip(P))
    pol.capture()
    if P["thumb_hold"] is not None:
        yield from pol.move(thumb(*P["thumb_hold"]), P["thumb_hold_T"], side="L")
    pol.phase = "L_lift"
    p, Rh = pol.hand_pose()
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), p + [0, 0, P["lift"]], 1.0), ("rot", "LeftHand", Rh, 0.3)])
    yield from pol.move(sol, P["lift_T"])
    pol.capture()


def lib_approach(pol: LeftPolicy):
    """The grasp library's approach (grasps.approach) for grasp_type on the bottle body: palm_frame at h = grasp_h
    above the base along the bottle axis, the palm facing the bottle along the reach direction grasp_az (the contact's
    outward normal is at grasp_az + 180 deg), standoff grasp_standoff, final target grasp_in past the contact pose."""
    P = pol.P
    bp, bR = pol.op("bottle")
    if P["grasp_variant"]:
        V = G.VARIANTS[P["grasp_variant"]]
        h = G.REGIONS[V["region"]]["h"]
        return G.approach(V["gtype"], "L", bR[:, 2], bp, P["grasp_r"], region=(h, P["grasp_az"] + 180.0), **V["place"])
    return G.approach(P["grasp_type"], "L", bR[:, 2], bp, P["grasp_r"], region=(P["grasp_h"], P["grasp_az"] + 180.0),
                      standoff=P["grasp_standoff"], press=P["grasp_in"])


def lib_shape(pol, close, squeeze=0.0, tsq=None):
    """The library hand shape for the left bottle grasp: VARIANTS[grasp_variant]["shape"] if set, else grasp_type with
    grasp_thumb_mode."""
    P = pol.P
    if P["grasp_variant"]:
        V = G.VARIANTS[P["grasp_variant"]]
        kw = dict(V["shape"])
        if not squeeze:
            kw.pop("squeeze", None)
        else:
            kw["squeeze"] = squeeze
        return G.shape(V["gtype"], "L", P["grasp_r"], close=close, **kw)
    return G.shape(P["grasp_type"], "L", P["grasp_r"], close=close, squeeze=squeeze, thumb_squeeze=tsq,
                   thumb=P["grasp_thumb_mode"])


def grasp_lift_lib(pol: LeftPolicy):
    """Library grasp (hoigenbench.agents.reference.grasps): the scripted rise over the table edge, then the planned
    palm_frame pose of a large-diameter wrap (type 1) on the bottle body: pre-grasp backed off along the palm normal
    (above, then level), a straight final approach along the normal to the PLANNED pose + grasp_in (no stop at the
    first palm contact: that left the bottle on the hypothenar edge), then the library's shape: close 0.6 (fingers),
    1.0 (thumb), squeeze. Then as before: wait for the assist, relieve the push, lift."""
    P = pol.P
    z_T = pol.C["table"]["z_top"]
    gt, r = P["grasp_type"], P["grasp_r"]
    ap = lib_approach(pol)
    pos, Rg = ap.contact_pos, ap.R
    pol.phase = "L_reach"
    lean = spine_lean(pol, pol.q_init[pol.idx["Spine1_flex"]] + P["lean1"], P["lean2"])
    if P["no_clav"]:
        lean.update({"L_clav_elev": 0.0, "L_clav_prot": 0.0})
    pre = lib_shape(pol, 0.0)
    pre_app = dict(pre)
    if P["grasp_thumb_flat"]:
        # approach with the thumb flat along the palm (CYL_OPEN's thumb): the library preshape's abducted, opposed
        # thumb meets the bottle first and stops the hand ~2 cm short of the planned palm pose (lib runs v4-v15)
        pre_app.update(lfing(thumb(-30, -10, 0, 0, 0)))
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), np.array([-0.21, -0.20, z_T + 0.10]), 1.0),
                             ("rot", "LeftHand", frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0]), 0.2)])
    yield from pol.move({**sol, **lean, **lfing(fingers(30, 1.2))}, 1.4)
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), ap.pre_pos + [0, 0, 0.06], 1.0), ("rot", "LeftHand", Rg, 0.3)])
    yield from pol.move({**sol, **pre_app}, 1.4)
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), ap.pre_pos, 1.0), ("rot", "LeftHand", Rg, 0.3)])
    yield from pol.move(sol, 0.8)
    pol.phase = "L_approach"
    sol, pe = pol.solve("L", [("LeftHand", (0, 0, 0), ap.pos, 1.0), ("rot", "LeftHand", Rg, 0.3)])
    palm = (lambda: pol.hand_forces("L", "bottle").get("LeftHand", 0) > 0.5) if P["grasp_stop_palm"] else None
    yield from pol.move(sol, 1.2, until=palm)
    yield from pol.hold(0.2)
    ph, _ = pol.hand_pose()
    pol.log.append((pol.obs["t"], "L_lib_approach", "wrist err mm", round(float(np.linalg.norm(ph - pos)) * 1000, 1),
                    "ik err mm", round(float(pe) * 1000, 1)))
    pol.phase = "L_close"
    g = {k: P["grip_close"] for k in L_GRIPS}
    T1, T2, T3 = P["grasp_close_T"]
    if P["grasp_thumb_flat"]:
        yield from pol.move(pre, 0.4, grip=g)               # the library preshape's thumb, now that the palm is on
    if P["grasp_press"]:          # press the palm in along the approach direction while the fingers close
        sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), pol.lp("LeftHand").copy() + P["grasp_press"] * ap.direction,
                                  1.0), ("rot", "LeftHand", Rg, 0.3)])
        yield from pol.move({**sol, **lib_shape(pol, 0.6)}, T1, grip=g)
    else:
        yield from pol.move(lib_shape(pol, 0.6), T1, grip=g)
    th = {} if P["grasp_thumb"] is None else lfing(thumb(*P["grasp_thumb"]))     # optional thumb override (deg)
    yield from pol.move({**lib_shape(pol, 1.0), **th}, T2)
    yield from pol.move({**lib_shape(pol, 1.0, P["grasp_squeeze"], P["grasp_tsq"]), **th}, T3)
    for _ in range(60):
        if pol.held():
            break
        yield pol.action()
    pol.phase = "L_settle"
    p, Rh = pol.hand_pose()
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), p, 1.0), ("rot", "LeftHand", Rh, 0.3)])
    yield from pol.move(sol, 0.3, grip=hold_grip(P))
    pol.capture()
    if P["thumb_hold"] is not None:
        yield from pol.move(thumb(*P["thumb_hold"]), P["thumb_hold_T"], side="L")
    pol.phase = "L_lift"
    p, Rh = pol.hand_pose()
    if P["lift_pause"]:
        # clear the table by dz, then pause T s: the assist re-seats the bottle in the palm (palm_creep) before the
        # lift-off height (E3 before E4)
        dz, Tp = P["lift_pause"]
        sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), p + [0, 0, dz], 1.0), ("rot", "LeftHand", Rh, 0.3)])
        yield from pol.move(sol, P["lift_T"] * dz / P["lift"] * 1.5)
        yield from pol.hold(Tp)
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), p + [0, 0, P["lift"]], 1.0), ("rot", "LeftHand", Rh, 0.3)])
    yield from pol.move(sol, P["lift_T"])
    pol.capture()


def path_chord(pol, qs, pts, T, until=None):
    """Min-jerk timing along a joint-space Catmull-Rom spline through target vectors qs, parameterized by the
    Cartesian chord length between the waypoints pts (the wrist positions): equal hand speed along the path instead
    of equal time per segment (uniform parameterization ran the short final approach as fast as the long transit)."""
    qs = [np.asarray(q, float) for q in qs]
    L = np.r_[0.0, np.cumsum([np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip(pts[:-1], pts[1:])])]
    u = L / max(L[-1], 1e-9)
    n = max(1, int(round(T * pol.hz)))
    for k in range(1, n + 1):
        s = minjerk(k / n)
        i = min(int(np.searchsorted(u, s, side="right")) - 1, len(qs) - 2)
        loc = (s - u[i]) / max(u[i + 1] - u[i], 1e-9)
        pol.tgt = catmull(qs, i + loc)
        yield pol.action()
        if until is not None and until():
            return True
    return False


def table_clearance(kin, side: str = "Left", links=("ForeArm", "Hand")) -> float:
    """Smallest distance (m) between the side's forearm / palm colliders and the table, at the kin model's current
    state (e.g. right after an IK solve on it)."""
    m, d = kin.m, kin.d
    import mujoco as _mj
    if not hasattr(kin, "_tab_geoms"):
        kin._tab_geoms = [g for g in range(m.ngeom) if (m.body(m.geom_bodyid[g]).name or "").startswith("table")
                          and (m.geom_contype[g] or m.geom_conaffinity[g])]
    arm = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in {f"{side}{k}" for k in links}
           and (m.geom_contype[g] or m.geom_conaffinity[g])]
    ft = np.zeros(6)
    return min([_mj.mj_geomDistance(m, d, a, b, 0.1, ft) for a in arm for b in kin._tab_geoms] or [0.1])


def top_reach(pol: LeftPolicy, links=("LeftHandThumb2", "LeftHandThumb3", "LeftHandIndex3", "LeftHandIndex4")) -> float:
    """Highest point (m, up the bottle axis from its base) of the left thumb's and index's distal links at the kin model's
    current state: each link's origin and its child's origin (the far end), plus 8 mm (finger half-thickness)."""
    k = pol.kin
    bp, bR = pol.op("bottle")
    m = k.m
    top = -1.0
    for ln in links:
        b = m.body(ln).id
        pts = [k.d.xpos[b]] + [k.d.xpos[c] for c in range(m.nbody) if m.body_parentid[c] == b and
                               not m.body(c).name.endswith("_pad")]
        for p_ in pts:
            top = max(top, float((bR.T @ (p_ - bp))[2]))
    return top + 0.008


def clear_grasp_z(pol: LeftPolicy, place, z0: float, lean: dict, margin: float = 0.008, step: float = 0.004,
                  z_max: float = 0.09, top_max: float | None = None):
    """(2026-11-13) The grasp height (m above the bottle base) for the left bottle grasp, IK on the private model with
    the reach's trunk lean in: the lowest z >= z0 at which the forearm and palm clear the table by `margin` at the
    contact pose, unless the thumb / index would then reach past top_max (top_reach), in which case z comes down
    (at most 2 cm below z0) until they do not, the table clearance giving way. c000's grasp_z (0.045) clears its
    forearm; SMPL-X neutral's distal forearm capsules are ~5 mm thicker and its shoulder ~5 cm higher, and at 0.045 the
    forearm landed on the table edge 30 mm short of the bottle (no palm contact, no grasp); raised for the table, its
    long thumb touched at 149-156 mm, above the bottle's shoulder (rubric cyl(L, bottle)). place(z) -> (wrist position,
    R). Returns (z, clearance m)."""
    saved = pol.tgt.copy()

    def solve_at(z):
        w, Rg = place(z)
        pol.tgt[:] = base
        for _ in range(5):         # re-solve from its own result: from the lap the first solve stops 3-7 cm short
            sol, pe = pol.solve("L", [("LeftHand", (0, 0, 0), w, 1.0), ("rot", "LeftHand", Rg, 0.3)])
            for k_, v in sol.items():
                pol.tgt[pol.idx[k_]] = v
            if pe < 0.002:
                break
        return table_clearance(pol.kin, "Left"), top_reach(pol)
    try:
        for k_, v in lean.items():
            pol.tgt[pol.idx[k_]] = v
        if pol.P.get("thumb_hold") is not None:
            # the thumb as it will hold the bottle (top_reach then sees how high the closed thumb wraps, not the open
            # one: final3_az24.5 planned 132 mm open and touched at 159 mm closed)
            pol.tgt[:] = pol.vec(thumb(*pol.P["thumb_hold"]), side="L")
        base = pol.tgt.copy()
        z = z0
        c, top = solve_at(z)
        while c < margin and z < z_max - 1e-9 and (top_max is None or top <= top_max):
            z = min(z_max, z + step)
            c, top = solve_at(z)
        while top_max is not None and top > top_max and z > z0 - 0.02 + 1e-9:
            z = max(z0 - 0.02, z - step)
            c, top = solve_at(z)
        return z, c
    finally:
        pol.tgt[:] = saved


def grasp_lift_scripted(pol: LeftPolicy):
    """One smooth reach (rise over the table edge, palm to the bottle's left side), close (thumb shape, fingers with
    the palm pressed in, thumb), relieve the arm's push once the assist holds the bottle, lift straight up."""
    P = pol.P
    z_T = pol.C["table"]["z_top"]
    bp, bR = pol.op("bottle")
    az = D(P["grasp_az"])
    n_w = np.array([math.cos(az), math.sin(az), 0.0])
    # placement from the grasp library: a large-diameter wrap's palm_frame on the bottle body at h = grasp_z, the palm
    # facing the bottle along the reach direction grasp_az (contact normal at grasp_az + 180). For the upright bottle
    # this is the scripted POWER geometry exactly (L_CYL_AX / L_CYL_C: 0.01 mm, 0.0002 in R)
    def place(z):
        w, R_, _ = G.palm_frame(P["grasp_type"], "L", bR[:, 2], bp, P["grasp_r"], region=(z, P["grasp_az"] + 180.0),
                                cx=P["grasp_cx"], **({} if P.get("grasp_tilt") is None else {"tilt_deg": P["grasp_tilt"]}))
        return w + 0.012 * n_w, R_
    lean = spine_lean(pol, pol.q_init[pol.idx["Spine1_flex"]] + P["lean1"], P["lean2"])
    gz = P["grasp_z"]
    if P.get("grasp_clear", not pol.c000):
        # (2026-11-13) raise the grasp until the forearm clears the table at the contact pose (body-measured; c000 off)
        sh = pol.C["objects"]["bottle"].get("shoulder_z", 0.15)
        gz, clr = clear_grasp_z(pol, place, gz, lean, margin=P.get("grasp_clear_margin", 0.008),
                                top_max=sh - P.get("grasp_top_margin", 0.008))
        pol.log.append((pol.obs["t"], "L_grasp_z", round(gz, 4), "table clearance mm", round(clr * 1000, 1),
                        "top mm", round(top_reach(pol) * 1000, 1)))
    w_pf, Rg, _ = G.palm_frame(P["grasp_type"], "L", bR[:, 2], bp, P["grasp_r"], region=(gz, P["grasp_az"] + 180.0),
                               cx=P["grasp_cx"], **({} if P.get("grasp_tilt") is None else {"tilt_deg": P["grasp_tilt"]}))

    def wrist_at(off):
        return w_pf + off
    pol.phase = "L_reach"
    p0, R0 = pol.hand_pose()
    if P["no_clav"]:
        lean.update({"L_clav_elev": 0.0, "L_clav_prot": 0.0})
    if P["smooth_reach"] == "bezier":
        # one movement from the lap: quadratic Bezier through a via point above/behind the table edge, ending at
        # the touch pose (palm on the bottle's side), the open hand and the lean blended on the same profile
        w_con = wrist_at(0.012 * n_w) + [0, 0, P["reach_dz"]]
        via = np.asarray(P["via"], float) if P["via"] is not None else w_con - 0.10 * n_w + [0, -0.12, 0.14]
        R_rise = frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0])      # fingers up, palm medial
        joints, sg, Q = plan_reach(pol, w_con, Rg, via=via, R_mid=R_rise if P["reach_fingers_up"] else None)
        palm = lambda: pol.hand_forces("L", "bottle").get("LeftHand", 0) > 0.5
        yield from run_path(pol, joints, sg, Q, P["reach_T"], shape={**lean, **lfing(CYL_OPEN)}, until=palm)
    elif P["smooth_reach"] == "via":
        # one minimum-jerk reach (joint-space Catmull-Rom through IK waypoints, one timing, no stops): out of the lap
        # to a via point just over the table edge (fingers up, palm medial), the pre-grasp beside the bottle in the
        # grasp orientation, then in to the contact pose (stops at the palm contact). Shorter than the scripted
        # retract-rise-over-down-in path (path ratio 1.70, LDLJ -12.7; M6 needs <= 1.6, M7 LDLJ >= -9)
        R_rise = frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0])
        via = np.asarray(P["via"], float) if P["via"] is not None else np.array([-0.20, -0.06, z_T + P["via_z"]])
        p0, _ = pol.hand_pose()
        # the scripted reach's (feasible, collision-free) waypoints, but one continuous path
        wps = [(np.array([-0.21, -0.20, z_T + 0.10]), R_rise, 0.2, {**lean, **lfing(fingers(30, 1.2))}),
               (wrist_at(-0.07 * n_w + [0, 0, 0.06]), Rg, 0.3, lfing(CYL_OPEN)),
               (wrist_at(-0.07 * n_w), Rg, 0.3, lfing(CYL_SHAPE) if P["via_overlap"] else {}),
               (wrist_at(P["via_in"] * n_w), Rg, 0.15, lfing(CYL_MID) if P["via_overlap"] else {})]
        tgt0 = pol.tgt.copy()
        qs, pts = [tgt0.copy()], [p0]
        pes = []
        for w, Rw, rw, extra in wps:
            for _ in range(3):           # re-solve from its own result: far seeds left the final pose ~2 cm short
                sol, pe = pol.solve("L", [("LeftHand", (0, 0, 0), w, 1.0), ("rot", "LeftHand", Rw, rw)])
                q = pol.vec({**sol, **extra})
                pol.tgt = q
                if pe < 0.002:
                    break
            pes.append(round(float(pe) * 1000, 1))
            qs.append(q)
            pts.append(np.asarray(w, float))
        pol.tgt = tgt0
        pol.log.append((pol.obs["t"], "L_via_reach", "ik err mm", pes))
        palm = lambda: pol.hand_forces("L", "bottle").get("LeftHand", 0) > 0.5
        yield from path_chord(pol, qs, pts, P["reach_T"], until=palm)
        yield from pol.hold(0.1)
    elif P["smooth_reach"] == "spline":
        # the scripted reach's waypoints (shortened), solved once and splined in joint space with one min-jerk
        # timing: no stops between segments (each stop costs LDLJ)
        R_rise = frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0])
        wps = [(np.array([-0.20, -0.19, z_T + P["via_z"]]), R_rise, 0.2, {**lean, **lfing(fingers(30, 1.2))}),
               (wrist_at(-P["pre_off"] * n_w + [0, 0, P["pre_up"]]), Rg, 0.3, lfing(CYL_OPEN)),
               (wrist_at(-P["pre_off"] * n_w), Rg, 0.3, {}),
               (wrist_at(0.012 * n_w), Rg, 0.3, {})]
        qs, seed = [pol.tgt.copy()], pol.seed_cmd()
        for w, Rw, rw, extra in wps:
            q, pe, ae, seed = pol.ik_from([("pos", "LeftHand", (0, 0, 0), w, 1.0), ("rot", "LeftHand", Rw, rw)], L_ARM,
                                          q_seed=seed, w_nom=1e-3)
            for kk, v in extra.items():
                q[pol.idx[kk]] = v
            for kk in list(lean) + [k for k in pol.names if k.startswith("L_") and k[2:] not in ARM]:
                if kk not in extra:
                    q[pol.idx[kk]] = qs[-1][pol.idx[kk]]
            qs.append(q)
        palm = lambda: pol.hand_forces("L", "bottle").get("LeftHand", 0) > 0.5
        yield from pol.path(qs, P["reach_T"], until=palm)
    elif P["smooth_reach"]:
        # one continuous reach through the scripted reach's (collision-free) waypoints, no stops: up out of the lap
        # with the fingers up, over the table edge high, turn to the grasp orientation above-beside the bottle,
        # down, in until the palm touches
        dz = np.array([0, 0, P["reach_dz"]])               # the scripted reach's hand ended ~2 cm above its target
        w_con = wrist_at(0.012 * n_w) + dz
        w_pre = wrist_at(-P["pre_off"] * n_w) + dz
        w_hi = w_pre + [0, 0, P["pre_up"]]
        w_lift = p0 + [-0.01, 0.0, 0.03]                    # turn the fingers up first (they reach under the table)
        w_rise = np.array([p0[0] - 0.03, p0[1], z_T + P["via_z"]])
        R_rise = frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0])      # fingers up, palm medial
        arm = [f"L_{j}" for j in ARM if not j.startswith("clav")]
        qs = cart_path(pol, [p0, w_lift, w_rise, w_hi, w_pre, w_con], [R0, R_rise, R_rise, Rg, Rg, Rg],
                       extra={**lean, **lfing(CYL_OPEN)}, joints=arm, extra_frac=0.6)
        palm = lambda: pol.hand_forces("L", "bottle").get("LeftHand", 0) > 0.5
        yield from pol.path(qs, P["reach_T"], until=palm)
    else:
        # (drink_water_scripted's reach) retract and rise: wrist up and back, fingers up, palm medial; lean forward
        sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), np.array([-0.21, -0.20, z_T + 0.10]), 1.0),
                                 ("rot", "LeftHand", frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0]),
                                  0.2)])
        yield from pol.move({**sol, **lean, **lfing(fingers(30, 1.2))}, 1.4)
        # pre-grasp: grasp orientation, offset from the bottle along -palm normal, above; then beside it
        sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), wrist_at(-0.07 * n_w + [0, 0, 0.06]), 1.0),
                                 ("rot", "LeftHand", Rg, 0.3)])
        yield from pol.move({**sol, **lfing(CYL_OPEN)}, 1.4)
        sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), wrist_at(-0.07 * n_w), 1.0), ("rot", "LeftHand", Rg, 0.3)])
        yield from pol.move(sol, 0.8)
        # approach until the palm touches
        pol.phase = "L_approach"
        sol, pe = pol.solve("L", [("LeftHand", (0, 0, 0), wrist_at(0.012 * n_w), 1.0), ("rot", "LeftHand", Rg, 0.3)])
        pol.log.append((pol.obs["t"], "L_approach_goal", list(np.round(wrist_at(0.012 * n_w), 4)), round(pe * 1000, 1)))
        palm = lambda: pol.hand_forces("L", "bottle").get("LeftHand", 0) > 0.5
        yield from pol.move(sol, 1.2, until=palm)
        yield from pol.hold(0.2)
        if P.get("approach_servo", 0 if pol.c000 else 3) and not palm():
            # (2026-11-13) closed loop on the measured wrist: the PD arm and the leaning trunk sag short of the planned
            # contact pose (SMPL-X neutral: 14 mm short, 25 mm high, the palm never on the bottle); shift the command by
            # the measured error until the palm touches (at most approach_servo corrections; c000: off, as tuned)
            goal = wrist_at(0.012 * n_w)
            corr = np.zeros(3)
            for _ in range(int(P.get("approach_servo", 3))):
                err = goal - pol.hand_pose()[0]
                corr = np.clip(corr + err, -0.05, 0.05)
                sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), goal + corr, 1.0), ("rot", "LeftHand", Rg, 0.3)])
                if (yield from pol.move(sol, 0.45, until=palm)):
                    break
                yield from pol.hold(0.1)
                if palm():
                    break
        pol.log.append((pol.obs["t"], "L_approach_end", list(np.round(pol.hand_pose()[0], 4)),
                        round(float(pol.hand_forces("L", "bottle").get("LeftHand", 0)), 1)))
    yield from close_and_lift(pol, n_w, Rg)


def close_and_lift(pol: LeftPolicy, n_w, Rg):
    """The left bottle grasp after the transport, the hand at (or near) the contact pose: press the palm in by press
    along n_w (unit reach direction, world), close (thumb shape, fingers, thumb; or a VARIANTS hand), wait for the
    assist, settle (arm relaxed to where the hand is, hold grips), thumb_hold, lift by lift. Rg: the grasp orientation
    (world rotation of LeftHand) kept during the press. grasp_lift_scripted ends with it; other transports (fluid.py)
    call it directly."""
    P = pol.P
    # close: thumb shape, fingers (the arm presses the palm in), thumb
    pol.phase = "L_close"
    p_now = pol.lp("LeftHand").copy()
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), p_now + P["press"] * n_w, 1.0), ("rot", "LeftHand", Rg, 0.3)])
    g = {k: P["grip_close"] for k in L_GRIPS}
    if P["grip_close_thumb"] is not None:     # a lighter thumb: at 0.5 it loaded the bottle at 47-71 N and bent back
        g["L_thumb"] = P["grip_close_thumb"]
    k = P["close_T_scale"]       # < 1: a quicker close, so E3 follows the reach sooner (M7 LDLJ window ends at E3)
    if P["grasp_variant"]:
        # a grasps.VARIANTS hand (e.g. bottle_natural_L) on the scripted approach (stopped at the palm, then pressed)
        yield from pol.move({**{kk: v for kk, v in lib_shape(pol, 0.0).items() if "thumb" in kk}}, 0.4 * k, grip=g)
        yield from pol.move({**sol, **lib_shape(pol, 0.6)}, 0.5 * k)
        yield from pol.move(lib_shape(pol, 1.0), 0.6 * k)
        yield from pol.move(lib_shape(pol, 1.0, squeeze=G.VARIANTS[P["grasp_variant"]]["shape"].get("squeeze", 0.25)),
                            0.4 * k)
    elif P["smooth_reach"] == "via" and P["via_overlap"]:
        # the thumb shape and the half-closed fingers came in over the end of the transport: press + close only
        pol.grip = pol.chan(g, GRIPS, pol.grip)
        yield from pol.move(sol, 0.3 * k)
    else:
        # thumb_via: the thumb goes round the side of the bottle at the index's height, through a via
        # posture (palmar abduction, de-rotated, straight: off the body) to the pre-wrap (thumb_shape, beside the
        # bottle), then wraps (thumb_close). The legacy shape swept it over the top of the body: thumb pad 20-22 mm
        # above the index contacts, at the shoulder. thumb_after: the thumb comes in after the fingers' close
        if P.get("thumb_via") is None:
            yield from pol.move(CYL_SHAPE if P["thumb_shape"] is None else thumb(*P["thumb_shape"]), 0.4 * k, side="L",
                                grip=g)
        elif not P.get("thumb_after"):
            yield from pol.move(thumb(*P["thumb_via"]), 0.25 * k, side="L", grip=g)
            yield from pol.move(thumb(*P["thumb_shape"]), 0.3 * k, side="L")
        else:
            pol.grip = pol.chan(g, GRIPS, pol.grip)
        yield from pol.move({**sol, **lfing(CYL_MID)}, 0.5 * k)
    if not P["grasp_variant"]:
        yield from pol.move(CYL_FCLOSE, 0.6 * k, side="L")
        if P.get("thumb_via") is not None and P.get("thumb_after"):
            yield from pol.move(thumb(*P["thumb_via"]), 0.25 * k, side="L")
            yield from pol.move(thumb(*P["thumb_shape"]), 0.3 * k, side="L")
        yield from pol.move(CYL_CLOSE if P["thumb_close"] is None else thumb(*P["thumb_close"]), 0.6 * k, side="L")
    for _ in range(30):
        if pol.held():
            break
        yield pol.action()
    # the assist holds it: stop pushing (arm to where the hand is), lighter squeeze
    pol.phase = "L_settle"
    p, Rh = pol.hand_pose()
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), p, 1.0), ("rot", "LeftHand", Rh, 0.3)])
    yield from pol.move(sol, 0.3, grip=hold_grip(P))
    pol.capture()
    if P["thumb_hold"] is not None:
        # the assist holds the bottle: slide the thumb (abduction / opposition lead, then MCP / IP flexion) into a
        # relaxed wrap instead of the closing command it is jammed against (CMC / MCP pushed past their limits)
        yield from pol.move(thumb(*P["thumb_hold"]), P["thumb_hold_T"], side="L")
    # lift straight up
    pol.phase = "L_lift"
    p, Rh = pol.hand_pose()
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), p + [0, 0, P["lift"]], 1.0), ("rot", "LeftHand", Rh, 0.3)])
    yield from pol.move(sol, P["lift_T"])
    pol.capture()


def cart_path(pol, pts, rots, extra=None, step=0.025, side="L", joints=None, w_nom=1e-3, extra_frac=1.0):
    """Target vectors along the polyline pts (pts[0] = where the hand is), every ~step m, the hand orientation slerped
    between the per-vertex rotations rots; extra = {actuator: value} blended in from the current targets over the
    whole path. Returns the list (first = the current targets) for LeftPolicy.path()."""
    from scipy.spatial.transform import Slerp
    pts = [np.asarray(p, float) for p in pts]
    seg = [np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])]
    L = float(sum(seg))
    n = max(2, int(math.ceil(L / step)))
    cum = np.r_[0, np.cumsum(seg)]
    slerps = [Slerp([0, 1], Rot.from_matrix([rots[i], rots[i + 1]])) for i in range(len(seg))]
    joints = joints or [f"{side}_{j}" for j in ARM]
    body = "LeftHand" if side == "L" else "RightHand"
    seed = pol.seed_cmd()
    q_nom = pol.kin.get(joints)
    q_cur = pol.tgt.copy()
    out = [q_cur.copy()]
    for k in range(1, n + 1):
        a = L * k / n
        i = min(int(np.searchsorted(cum, a, side="right")) - 1, len(seg) - 1)
        u = min(1.0, (a - cum[i]) / max(seg[i], 1e-9))
        p = pts[i] + (pts[i + 1] - pts[i]) * u
        Rt = slerps[i](u * u * (3 - 2 * u)).as_matrix()
        q, pe, ae, seed = pol.ik_from([("pos", body, (0, 0, 0), p, 1.0), ("rot", body, Rt, 0.3)], joints, q_seed=seed,
                                      q_nom=q_nom, w_nom=w_nom, iters=150)
        if extra:
            r = min(1.0, k / (extra_frac * n))
            for kk, v in extra.items():
                j = pol.idx[kk]
                q[j] = q_cur[j] + (v - q_cur[j]) * r
        out.append(q)
    return out


def plan_reach(pol, p_goal, R_goal, via=None, n_wp=10, w_rot=0.3, w_nom_path=1e-4, joints=None, R_mid=None):
    """(After right_cup.plan_reach, re-implemented here.) IK waypoints for a straight or quadratic-Bezier (via) wrist
    path from the commanded pose to (p_goal, R_goal), orientation slerped; each waypoint regularised toward the
    start/goal joint blend. Returns (joints, s_grid, Q)."""
    from scipy.spatial.transform import Slerp
    joints = joints or L_ARM_NC
    k = pol.kin
    seed = pol.seed_cmd()
    q0 = k.get(joints)
    p0, R0 = k.body("LeftHand")
    ik(k, [("pos", "LeftHand", (0, 0, 0), p_goal, 1.0), ("rot", "LeftHand", R_goal, w_rot)], joints, q_nom=q0,
       w_nom=1e-3, iters=400)
    qg = k.get(joints)
    sl = (Slerp([0.0, 1.0], Rot.from_matrix(np.stack([R0, R_goal]))) if R_mid is None else
          Slerp([0.0, 0.45, 1.0], Rot.from_matrix(np.stack([R0, R_mid, R_goal]))))   # e.g. fingers up mid-way
    k.d.qpos[:] = seed
    k.fk()
    Q, s_grid = [q0], np.linspace(0.0, 1.0, n_wp + 1)
    for s in s_grid[1:-1]:
        p = p0 + s * (p_goal - p0) if via is None else (1 - s) ** 2 * p0 + 2 * s * (1 - s) * np.asarray(via) + s ** 2 * p_goal
        ik(k, [("pos", "LeftHand", (0, 0, 0), p, 1.0), ("rot", "LeftHand", sl(s).as_matrix(), w_rot)], joints,
           q_nom=q0 + s * (qg - q0), w_nom=w_nom_path, iters=300)
        Q.append(k.get(joints))
    Q.append(qg)
    return joints, s_grid, np.array(Q)


def run_path(pol, joints, s_grid, Q, T, shape=None, until=None):
    """One min-jerk timing over T s along a cubic spline through the waypoints; `shape` ({actuator: value}) blends
    on the same profile."""
    from scipy.interpolate import CubicSpline
    spl = CubicSpline(s_grid, Q, axis=0, bc_type="natural")
    ids = np.array([pol.idx[j] for j in joints])
    start = pol.tgt.copy()
    goal = pol.vec(shape) if shape else start.copy()
    n = max(1, int(round(T * pol.hz)))
    for i in range(1, n + 1):
        s = minjerk(i / n)
        tgt = start + s * (goal - start)
        tgt[ids] = np.clip(spl(s), pol.lo[ids], pol.hi[ids])
        pol.tgt = tgt
        yield pol.action()
        if until is not None and until():
            return True
    return False


# ---- phase 2: present the bottle for unscrewing ----------------------------------------------------------------------
TRUNK_LAG = D(1.7)          # each spine joint sits ~1.7 deg short of its target under the lean (measured)


def bottle_move(pol: LeftPolicy, p, axis, T, local=(0, 0, 0), joints=None, hold=0.0, stiff=None, until=None,
                trunk=None, R_bottle=None):
    """Carry the held bottle so that its point `local` (bottle frame) reaches p with its axis along `axis` (twist
    about the axis left free), min-jerk in joint space over T s. trunk = {spine joint: target} ramps in on the same
    profile; the IK then plans on the predicted trunk (target - TRUNK_LAG)."""
    joints = joints or L_ARM_NC
    seed = pol.seed_cmd()
    if trunk:
        pol.kin.set_joints({k: v - TRUNK_LAG * np.sign(v) for k, v in trunk.items()})
        seed = pol.kin.d.qpos.copy()
    tasks = pol.bottle_tasks(np.asarray(p, float), np.asarray(axis, float), local)
    if R_bottle is not None:                          # full orientation (the twist about the axis too)
        tasks = [tasks[0], ("rot", "LeftHand", np.asarray(R_bottle) @ pol.off[1].T, 1.0)]
    q, pe, ae, _ = pol.ik_from(tasks, joints, q_seed=seed)
    for k, v in (trunk or {}).items():
        q[pol.idx[k]] = v
    pol.log.append((pol.obs["t"], "bottle_move", list(np.round(p, 3)), round(pe * 1000, 1), round(math.degrees(ae), 1)))
    yield from pol.move(q, T, stiff=stiff, until=until)
    if hold > 0:
        yield from pol.hold(hold)
    return pe, ae


def trunk_pose(pol, lean=None):
    """Trunk targets: Spine1_flex = init + lean[0], Spine2_flex = lean[1] (lean None: upright = the t = 0 trunk)."""
    l1, l2 = (0.0, float(pol.q_init[pol.idx["Spine2_flex"]])) if lean is None else lean
    return spine_lean(pol, float(pol.q_init[pol.idx["Spine1_flex"]] + l1), float(l2))


def trunk_lean(pol):
    """Trunk for the presentation (present_lean; None = upright)."""
    return trunk_pose(pol, pol.P["present_lean"])


def lean(pol: LeftPolicy, lean=None, T=1.5, p=None, axis=None, local=(0, 0, 0)):
    """Ramp the trunk to `lean` ((Spine1 add, Spine2) rad; None = upright) over T s while holding the bottle where it
    is (or at p / axis), servoed on the live trunk."""
    pol.phase = "L_lean" if lean is not None else "L_unlean"
    if p is None:
        pb, Rb = pol.op("bottle")
        p, axis = pb + Rb @ np.asarray(local, float), Rb[:, 2] if axis is None else axis
    yield from servo(pol, p, axis, T, local=local, trunk=trunk_pose(pol, lean))


def present(pol: LeftPolicy, p=None, axis=None, T=None, hold=None, until=None, max_wait=120.0, R_bottle=None,
            gain=None, gain_a=None, stiff=None):
    """Bottle base at p (world), axis along `axis` (default: the presentation pose), the trunk lean ramping in on the
    way (present_lean), then hold it steady (servo) for `hold` s and, if `until` is given, on until until() is True
    (checked every 0.1 s, at most max_wait s more)."""
    P = pol.P
    pol.phase = "L_present"
    p = P["present_p"] if p is None else p
    axis = P["present_axis"] if axis is None else axis
    # aim 1 cm high (the open-loop move can end ~0.5 cm low: the 60 deg tilted base rim is 1.5 cm above the table),
    # the servo hold then settles it onto p
    Rq = None if P["present_q"] is None else quat_wxyz_to_R(P["present_q"])
    if R_bottle is not None:                          # e.g. the first presentation's exact orientation (re-screw)
        Rq = np.asarray(R_bottle, float)
    if Rq is not None:
        axis = Rq[:, 2]
    yield from bottle_move(pol, np.asarray(p, float) + [0, 0, 0.01], axis, P["present_T"] if T is None else T,
                           trunk=trunk_lean(pol), R_bottle=Rq)
    pol.phase = "L_present_hold"
    st = None if P["hold_stiff"] is None else {"L_arm": P["hold_stiff"]}
    if stiff is not None:
        st = stiff
    gk = {} if gain is None else {"gain": gain}
    if gain_a is not None:
        gk["gain_a"] = gain_a
    lk = bool(P["lock_rot"]) or Rq is not None
    if Rq is None:
        yield from hold_bottle(pol, p, axis, 1.0, stiff=st)             # settle the axis first
    yield from hold_bottle(pol, p, axis, max(0.0, (P["present_hold"] if hold is None else hold) - (Rq is None)),
                           stiff=st, lock_rot=lk, R_bottle=Rq, **gk)
    if getattr(pol, "present_R", None) is None:
        pol.present_R = pol.op("bottle")[1].copy()    # remembered for the re-presentation (same twist)
    if until is not None:
        pol.phase = "L_present_wait"
        yield from hold_bottle(pol, p, axis, max_wait, stiff=st, until=until, lock_rot=lk, R_bottle=Rq, **gk)
    pb, Rb = pol.op("bottle")
    pol.log.append((pol.obs["t"], "presented", pb.round(4).tolist(), round(math.degrees(math.acos(min(1.0, Rb[2, 2]))), 1)))


def servo(pol: LeftPolicy, p_fn, axis, T, local=(0, 0, 0), every=0.1, gain=0.15, gain_a=0.12, max_corr=0.08,
          joints=None, until=None, stiff=None, trunk=None, trunk_T=None, lock_rot=False, R_bottle=None, corr0=None):
    """Bottle point `local` follows p_fn(s) (s = 0..1 over T s; or a fixed point) with its axis along `axis`, the hand
    target re-solved every `every` s with integral corrections of the measured position and axis errors (the grasp
    contacts push the hand steadily: open-loop poses end up cm off). Linear target steps between re-solves."""
    joints = joints or L_ARM_NC
    a_des = np.asarray(axis, float) / np.linalg.norm(axis)
    p_of = p_fn if callable(p_fn) else (lambda s, p=np.asarray(p_fn, float): p)
    corr = np.zeros(3) if corr0 is None else np.asarray(corr0, float).copy()
    a_cmd = a_des.copy()
    n_step = max(1, int(round(every * pol.hz)))
    # this servo times itself on the episode clock: under a faster tempo (pol.hz =
    # base / k) its durations shrink by k like every tick-counted primitive (k = 1 without tempo: unchanged)
    tf = pol.tempo_factor() if hasattr(pol, "tempo_factor") else 1.0
    T, every = T / tf, every / tf
    t0 = pol.obs["t"]
    stiff1 = None if stiff is None else pol.chan(stiff, ("trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs"), pol.stiff)
    tr0 = {k: float(pol.tgt[pol.idx[k]]) for k in (trunk or {})}
    trunk_T = T if trunk_T is None else trunk_T / tf
    if lock_rot:
        # hold the whole hand orientation (the bottle's twist about its axis too: the right hand twists the cap),
        # reference = the measured hand turned so the bottle axis is a_des; integral on the orientation error
        _, R_a0 = pol.hand_pose()
        _, Rb0 = pol.op("bottle")
        ax = np.cross(Rb0[:, 2], a_des)
        ang = math.asin(min(1.0, float(np.linalg.norm(ax))))
        R_ref = (Rot.from_rotvec(ax / max(np.linalg.norm(ax), 1e-12) * ang).as_matrix() if ang > 1e-6 else np.eye(3)) @ R_a0
        if R_bottle is not None:
            R_ref = np.asarray(R_bottle) @ pol.off[1].T
        pol.seed_cmd()
        _, R_c0 = pol.kin.body("LeftHand")
        rv_int = Rot.from_matrix(R_c0 @ R_ref.T).as_rotvec()
    while True:
        s = min(1.0, (pol.obs["t"] - t0) / max(T, 1e-9))
        pb, Rb = pol.op("bottle")
        p_des = p_of(minjerk(s))
        err = p_des - (pb + Rb @ np.asarray(local, float))
        corr = np.clip(corr + gain * err, -max_corr, max_corr)
        a_cmd = a_cmd + gain_a * (a_des - Rb[:, 2])
        a_cmd /= np.linalg.norm(a_cmd)
        if math.acos(min(1.0, float(a_cmd @ a_des))) > D(12):          # bounded axis correction
            a_cmd = a_des + (a_cmd - a_des) * 0.9
            a_cmd /= np.linalg.norm(a_cmd)
        s2 = min(1.0, (pol.obs["t"] + every - t0) / max(T, 1e-9))
        if lock_rot:
            _, R_a = pol.hand_pose()
            # (2026-11-13) counter-twist: the conductor may turn the held bottle about its own axis by tw rad while the
            # right hand turns the cap the other way (people twist bottle and cap in opposite directions); 0 otherwise
            tw = float(pol.twist_fn()) if getattr(pol, "twist_fn", None) is not None else 0.0
            R_tw = Rot.from_rotvec(a_des * tw).as_matrix() if tw else np.eye(3)
            if R_bottle is not None:
                # close the loop on the BOTTLE's orientation: R_ref came from the hand -> bottle offset captured at the
                # grasp, which drifts (weld settling / palm creep); integrating the hand's own error left the
                # re-presented bottle 7-10 deg off the first presentation, and the cap phase's cached twist
                # window was rejected (5-6 screw strokes instead of 3-4)
                rv_int = rv_int + gain_a * Rot.from_matrix(R_tw @ np.asarray(R_bottle) @ Rb.T).as_rotvec()
            else:
                rv_int = rv_int + gain_a * Rot.from_matrix(R_tw @ R_ref @ R_a.T).as_rotvec()
                if not pol.c000:
                    # (2026-11-13) close the loop on the BOTTLE's axis too: the hand reference came from the grasp's
                    # hand -> bottle offset, and SMPL-X's bottle sat 9-12 deg off the presentation axis while the hand
                    # was on target (the weld settled after the capture), shrinking the right hand's window 110 -> 70
                    ax_e = np.cross(Rb[:, 2], R_tw @ a_des)
                    ang_e = math.asin(min(1.0, float(np.linalg.norm(ax_e))))
                    if ang_e > 1e-6:
                        rv_int = rv_int + gain_a * ax_e / np.linalg.norm(ax_e) * ang_e
            nrm = np.linalg.norm(rv_int)
            if nrm > 0.3:
                rv_int *= 0.3 / nrm
            op, oR = pol.off
            tasks = [("pos", "LeftHand", op + oR @ np.asarray(local, float), p_of(minjerk(s2)) + corr, 1.0),
                     ("rot", "LeftHand", Rot.from_rotvec(rv_int).as_matrix() @ R_tw @ R_ref, 1.0)]
        else:
            tasks = pol.bottle_tasks(p_of(minjerk(s2)) + corr, a_cmd, local)
        q, pe, ae, _ = pol.ik_from(tasks, joints, iters=60)
        if trunk:                                      # trunk targets ramp (min-jerk over trunk_T); IK on the live trunk
            st = minjerk(min(1.0, (pol.obs["t"] + every - t0) / max(trunk_T, 1e-9)))
            for k, v in trunk.items():
                q[pol.idx[k]] = tr0[k] + (v - tr0[k]) * st
        q0 = pol.tgt.copy()
        for k in range(1, n_step + 1):
            pol.tgt = q0 + (q - q0) * k / n_step
            if stiff1 is not None:
                pol.stiff = stiff1
            yield pol.action()
            if until is not None and until():
                pol.corr = corr
                return True
        if pol.obs["t"] - t0 >= T - 1e-9:
            break
    pol.corr = corr
    pol.log.append((pol.obs["t"], "servo_end", np.round(err * 1000, 1).tolist(), np.round(corr * 1000, 1).tolist(),
                    round(pe * 1000, 1), round(math.degrees(ae), 1)))
    return False


def hold_bottle(pol: LeftPolicy, p, axis, T, local=(0, 0, 0), **kw):
    """Hold the bottle point `local` at p (axis along `axis`) for T s, with servo corrections."""
    return (yield from servo(pol, p, axis, T, local, **kw))


# ---- phase 3: pour --------------------------------------------------------------------------------------------------
def bottle_count(pol):
    from hoigenbench.sim.objects._geom import inside_profile
    P = pol.obs.get("particles")
    if P is None or len(P) == 0:
        return None
    pb, Rb = pol.op("bottle")
    return int(inside_profile((np.asarray(P) - pb) @ Rb, pol.C["objects"]["bottle"]["interior_profile"]).sum())


def pour_table(pol, T_up, T_mouth, theta_max, ux, step=5.0, seeds=16):
    """IK nodes (theta_deg, target vector) for the tilt sweep: the mouth moves from T_up to T_mouth while the bottle
    tilts its top toward ux (smoothstep over 0..80 deg), then stays there. Solved at theta_max from random seeds
    (the continuation from upright gets stuck: the pour needs the forearm pronated), then backwards to 0."""
    mouth = np.array([0.0, 0.0, pol.C["objects"]["bottle"]["mouth_z"]])
    tax = np.cross([0.0, 0.0, 1.0], ux)
    joints = L_ARM_NC

    def target(th):
        s = min(1.0, th / 80.0)
        s = s * s * (3 - 2 * s)
        return T_up + (T_mouth - T_up) * s, Rot.from_rotvec(tax * D(th)).apply([0, 0, 1])
    base = pol.seed_cmd()
    q_now = pol.kin.get(joints)
    rng = np.random.default_rng(0)
    best = None
    p_end, a_end = target(theta_max)
    for k in range(seeds):
        qs = base.copy()
        pol.kin.d.qpos[:] = qs
        seed = {"L_forearm_pron": rng.uniform(30, 80), "L_shoulder_rot": rng.uniform(-30, 40),
                "L_shoulder_abd": rng.uniform(0, 40), "L_elbow_flex": rng.uniform(40, 100),
                "L_shoulder_flex": rng.uniform(40, 85), "L_wrist_flex": rng.uniform(-30, 30),
                "L_wrist_dev": rng.uniform(-10, 20)}
        for n_, v in seed.items():
            pol.kin.d.qpos[pol.kin.qadr[pol.kin.idx[n_]]] = D(v)
        q, pe, ae, qk = pol.ik_from(pol.bottle_tasks(p_end, a_end, mouth), joints, q_seed=pol.kin.d.qpos.copy(),
                                    w_nom=1e-5, iters=300)
        qj = np.array([qk[pol.kin.qadr[pol.kin.idx[j]]] for j in joints])
        cost = pe + 0.05 * ae + 0.002 * float(np.linalg.norm(qj - q_now))
        if best is None or cost < best[0]:
            best = (cost, pe, ae, qk)
    nodes = []
    qk = best[3]
    ths = list(np.arange(theta_max, -1e-9, -step))
    for th in ths:
        pt, at = target(th)
        q, pe, ae, qk = pol.ik_from(pol.bottle_tasks(pt, at, mouth), joints, q_seed=qk, w_nom=1e-4, iters=150)
        nodes.append((float(th), q, pe, ae, qk.copy()))
    nodes.reverse()
    pol.log.append((pol.obs["t"], "pour_table", [(round(th), round(pe * 1000, 1), round(math.degrees(ae), 1))
                                                  for th, _, pe, ae, _ in nodes[::2]]))
    return nodes


def table_at(nodes, th):
    ths = [n[0] for n in nodes]
    th = min(max(th, ths[0]), ths[-1])
    i = min(int(np.searchsorted(ths, th, side="right")) - 1, len(nodes) - 2)
    u = (th - ths[i]) / (ths[i + 1] - ths[i])
    return nodes[i][1] + (nodes[i + 1][1] - nodes[i][1]) * u


class Aim:
    """Closed-loop pour aim: every aim_every ticks, the measured mouth (bottle pose x mouth offset) is compared with
    the pour target recomputed from the MEASURED cup (rim + pour_dz, pour_back toward the bottle, + aim_lead along
    the pour direction for the stream's throw) on the same tilt schedule as pour_table; the error is integrated
    (aim_gain, |.| <= aim_max) and the pour IK re-solved at the current tilt from that node's seed with the target
    shifted by the integral. The joint correction (re-solved minus table) is added to the table's targets until the
    next update. The pour was open-loop: the bottle sat up to ~1.5 cm off the planned mouth pose, and the stream
    missed the cup (three full runs: 547 / 314 / 116 particles poured into the same cup)."""

    def __init__(self, pol, nodes, T_up, ux, mouth, bias=None):
        self.pol, self.nodes, self.T_up, self.ux, self.mouth = pol, nodes, np.asarray(T_up, float), ux, mouth
        self.bias = np.zeros(3) if bias is None else np.asarray(bias, float)    # (test) the plan's model error
        self.tax = np.cross([0.0, 0.0, 1.0], ux)
        self.acc = np.zeros(3)
        self.dz_keep = 0.0                  # m, lift added so the bottle body / shoulder clears the cup hand's thumb
        self.keep_min = None
        B = pol.C["objects"]["bottle"]
        # bottle side profile (radius, z) in its frame: body, shoulder cone, neck
        self.prof = np.array([[B["radius"], 0.0], [B["radius"], B["shoulder_z"]],
                              [B["neck_radius"], B["shoulder_z"] + 0.030], [B["neck_radius"], B["mouth_z"]]])
        self.dq = None
        self.k = 0
        self.err_xy = 0.0
        self.hist = []

    def target(self, th):
        pol, P, C = self.pol, self.pol.P, self.pol.C
        # the measured cup, unless the bottle touches it (then the last free reading: chasing a cup the bottle pushes
        # only pushes it further; no-water smoke test nw_aim3)
        if getattr(self, "cup", None) is None or pol.force("bottle", "cup") < 0.5:
            self.cup = pol.op("cup")
        cp, cR = self.cup
        rim = cp + cR @ np.array([0, 0, C["objects"]["cup"]["rim_z"]])
        T_mouth = rim + [0, 0, P["pour_dz"]] - (P["pour_back"] - P["aim_lead"]) * self.ux
        s = min(1.0, th / 80.0)
        s = s * s * (3 - 2 * s)
        return self.T_up + (T_mouth - self.T_up) * s, Rot.from_rotvec(self.tax * D(th)).apply([0, 0, 1])

    def step(self, th, q_table):
        pol, P = self.pol, self.pol.P
        if self.k % P["aim_every"] == 0:
            pt, at = self.target(th)
            if P["aim_keepout"]:
                c = self.clearance()
                self.keep_min = c if self.keep_min is None else min(self.keep_min, c)
                if c < P["keep_margin"]:
                    self.dz_keep = min(P["keep_max"], self.dz_keep + 0.5 * (P["keep_margin"] - c))
                else:
                    self.dz_keep *= 0.97
                pt = pt + np.array([0.0, 0.0, self.dz_keep])
            pb, Rb = pol.op("bottle")
            m_act = pb + Rb @ self.mouth
            err = pt - m_act
            self.err_xy = float(np.linalg.norm(err[:2]))
            # xy only: z error is mostly tracking lag of the fast tilt, and integrating it lowered the bottle onto the
            # cup rim (aim_az25: acc z -30 mm, bottle-cup contact, the xy correction then pushed the cup, not the stream)
            self.acc = np.clip(self.acc + P["aim_gain"] * err * np.array([1.0, 1.0, 0.0]), -P["aim_max"], P["aim_max"])
            ths = [n_[0] for n_ in self.nodes]
            i = int(np.argmin([abs(t_ - th) for t_ in ths]))
            q, pe, ae, _ = pol.ik_from(pol.bottle_tasks(pt + self.acc + self.bias, at, self.mouth), L_ARM_NC,
                                       q_seed=self.nodes[i][4], w_nom=1e-4, iters=60)
            self.dq = q - q_table
            self.hist.append((round(float(pol.obs["t"]), 2), round(th, 1), np.round(err * 1000, 1).tolist(),
                              np.round(self.acc * 1000, 1).tolist(), round(float(pe) * 1000, 1),
                              round(float(np.abs(self.dq[[pol.idx[j] for j in L_ARM_NC]]).max()), 3)))
        self.k += 1
        return q_table + (self.dq if self.dq is not None else 0.0)

    def clearance(self):
        """Smallest distance (m) from the keep-out links (the cup hand's thumb, ~9 mm capsules) to the bottle's side
        profile, minus the capsule radius."""
        pol = self.pol
        pb, Rb = pol.op("bottle")
        best = 1.0
        for name in pol.P["keep_links"]:
            if name not in pol.links:
                continue
            loc = Rb.T @ (pol.lp(name) - pb)
            q = np.array([math.hypot(loc[0], loc[1]), loc[2]])
            for a, b in zip(self.prof[:-1], self.prof[1:]):
                ab = b - a
                u = float(np.clip((q - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0))
                best = min(best, float(np.linalg.norm(q - (a + u * ab))) - 0.009)
        return best

    def summary(self):
        e = [np.linalg.norm(h[2][:2]) for h in self.hist]
        return {"n": len(self.hist), "err_xy_mm_first": round(float(e[0]), 1) if e else None,
                "err_xy_mm_med": round(float(np.median(e)), 1) if e else None,
                "err_xy_mm_last": round(float(e[-1]), 1) if e else None,
                "acc_mm": np.round(self.acc * 1000, 1).tolist(), "dz_keep_mm": round(self.dz_keep * 1000, 1),
                "keep_min_mm": None if self.keep_min is None else round(self.keep_min * 1000, 1), "hist": self.hist[::5]}


def pour(pol: LeftPolicy, cup_xy=None):
    """Mouth over the cup from the -x side (pour_dz above the rim, pour_back toward the bottle), tilt to 70 deg, then
    +pour_rate deg/s up to theta_max, hold until (particles out of the bottle) >= target - pour_lead, tilt back."""
    from hoigenbench.sim.objects._geom import profile_volume
    P, C = pol.P, pol.C
    pol.phase = "L_pour_plan"
    cp, cR = pol.op("cup")
    if cup_xy is not None:
        cp = np.r_[cup_xy, cp[2]]
    rim = cp + cR @ np.array([0, 0, C["objects"]["cup"]["rim_z"]])
    ux = np.array([1.0, 0.0, 0.0])
    T_mouth = rim + [0, 0, P["pour_dz"]] - P["pour_back"] * ux
    T_up = rim + np.array([-0.11, -0.04, 0.17])           # upright there: base ~5 cm above the table
    mouth = np.array([0.0, 0.0, C["objects"]["bottle"]["mouth_z"]])
    pol.phase = "L_pour_approach"
    # (opt-in pour_direct) from the presented tilt straight into the 70 deg pour node, through the 40 deg
    # node (mouth ~10 cm above the rim), as one movement: no stop upright above the cup (60 -> 0 -> 70 deg), ~3 s saved
    direct = bool(P.get("pour_direct", False))
    if not direct:
        yield from bottle_move(pol, T_up, (0, 0, 1), 1.6, local=mouth)
        yield from hold_bottle(pol, T_up, (0, 0, 1), 0.6, local=mouth)
    corr = getattr(pol, "corr", np.zeros(3)) if not direct else np.zeros(3)
    # pour_bias (test only): shifts the open-loop plan (not the aim's target), to emulate an arm that ends a few cm
    # off the planned mouth pose (in full runs the mouth was 26-39 mm short of the cup in x)
    bias = np.zeros(3) if P["pour_bias"] is None else np.asarray(P["pour_bias"], float)
    nodes = pour_table(pol, T_up + corr + bias, T_mouth + corr + bias, P["theta_max"], ux)
    cup_prof = C["objects"]["cup"]["interior_profile"]
    v_p = C["particles"]["v_p"]
    N = pol.info.get("n_particles") or C["particles"]["N"]
    n_target = profile_volume(cup_prof, cup_prof[0][0] + P["fill"] * C["objects"]["cup"]["inner_height"]) / v_p
    n0 = bottle_count(pol)
    if not direct:
        yield from pol.move(table_at(nodes, 0.0), 0.3)
    aim = Aim(pol, nodes, T_up + corr, ux, mouth, bias) if P["pour_aim"] else None

    def cmd(th):
        q = table_at(nodes, th)
        return q if aim is None else aim.step(th, q)
    pol.phase = "L_pour_tilt"
    th_start = float(P.get("pour_direct_th", 70.0)) if direct else 70.0
    if direct:
        yield from pol.path([pol.tgt.copy(), table_at(nodes, 40.0), table_at(nodes, th_start)],
                            float(P.get("pour_direct_T", 1.6)))
    n = int(round(1.2 * pol.hz)) if not direct else 0
    for k in range(1, n + 1):
        pol.tgt = cmd(70.0 * minjerk(k / n))
        yield pol.action()
    th, t0, out, stall = th_start, pol.obs["t"], 0, 0.0
    while pol.obs["t"] - t0 < P["pour_timeout"]:
        if aim is None or aim.err_xy <= P["aim_gate"] or stall >= P["aim_stall_max"]:
            th = min(P["theta_max"], th + P["pour_rate"] / pol.hz)
        else:                                            # off target: hold the tilt (at most aim_stall_max s in all)
            stall += 1.0 / pol.hz
        pol.tgt = cmd(th)
        yield pol.action()
        nb = bottle_count(pol)
        if nb is None:
            if th >= P["theta_max"] and pol.obs["t"] - t0 > (P["theta_max"] - 70) / P["pour_rate"] + 1.0:
                break
            continue
        out = n0 - nb
        if out >= n_target - P["pour_lead"]:
            break
    if aim is not None:
        pol.log.append((pol.obs["t"], "pour_aim", aim.summary()))
    pol.phase = "L_pour_back"
    th0 = th
    n = int(round(1.0 * pol.hz))
    for k in range(1, n + 1):
        pol.tgt = cmd(th0 + (40.0 - th0) * minjerk(k / n))
        yield pol.action()
    pol.pour_log = {"n_target": round(n_target, 1), "theta_stop": round(th0, 1), "out_at_stop": out,
                    "t_stop": round(pol.obs["t"], 2)}
    n = int(round(0.8 * pol.hz))
    for k in range(1, n + 1):
        pol.tgt = cmd(40.0 * (1 - minjerk(k / n)))
        yield pol.action()


# ---- phase 4: set down, hold, release, home ------------------------------------------------------------------------
def set_down(pol: LeftPolicy, xy=None, T=1.6, hold_T=0.6, lower_T=1.5, check=None, trunk=None, level=False):
    """Carry the bottle upright above (x, y), lower it onto the table at low arm stiffness (servoed: the hand is
    pushed by the grasp contacts), stop at first bottle-table contact and keep that pose."""
    P = pol.P
    z_T = pol.C["table"]["z_top"]
    xy = np.asarray(P["set_xy"] if xy is None else xy, float)
    check = P["setdown_check"] if check is None else check
    pol.phase = "L_set_carry"
    up = np.array([0.0, 0.0, 1.0])
    hi = np.r_[xy, z_T + 0.03]
    yield from bottle_move(pol, hi, up, T, trunk=trunk)
    yield from hold_bottle(pol, hi, up, hold_T, **({"gain_a": 0.3} if level else {}))
    pol.phase = "L_set_lower"
    touch = lambda: pol.force("bottle", "table") > 0.05
    lo = np.r_[xy, z_T - 0.003]
    done = yield from servo(pol, lambda s: hi + (lo - hi) * s, up, lower_T, stiff={"L_arm": 0.7}, until=touch,
                            gain_a=0.2)
    lo2 = lo.copy()
    for _ in range(4):                                  # not down yet: keep lowering, 1 cm per 0.5 s
        if done or touch():
            break
        lo2 = lo2 - [0, 0, 0.01]
        done = yield from servo(pol, lo2, up, 0.5, stiff={"L_arm": 0.7}, until=touch, gain_a=0.2,
                                corr0=getattr(pol, "corr", None) if check else None)

    def rests():
        pb_, Rb_ = pol.op("bottle")
        return (pol.force("bottle", "table") > 0.05 or pb_[2] <= z_T + 0.001) and Rb_[2, 2] > math.cos(D(10))
    # make sure it RESTS (a touch can be a transient: one run stopped 3 mm up, E11 only at 107 s): resting for
    # 0.1 s, else 3 mm lower again, at most 2 cm in all
    extra = 0.0
    while check:
        ok = True
        for _ in range(max(1, int(round(0.1 * pol.hz)))):
            yield pol.action()
            if not rests():
                ok = False
                break
        if ok or extra >= 0.02:
            break
        extra += 0.003
        # (keep the servo's integral: restarting it at 0 jumped the command ~35 mm back up, w setdown/w_az25)
        yield from servo(pol, lo2 - [0, 0, extra], up, 0.3, stiff={"L_arm": 0.7}, until=rests, gain_a=0.2,
                         corr0=getattr(pol, "corr", None))
    if extra:
        pol.log.append((pol.obs["t"], "set_down_extra_mm", round(extra * 1000, 1), rests()))
    if level:
        # stand it upright before letting go: a leaning final set-down (10-28 deg) toppled off its base after the
        # release (18 -> 57 deg, on the floor). Tilted: lift 1.5 cm, level in the air, lower again
        tilt = lambda: math.degrees(math.acos(min(1.0, float(pol.op("bottle")[1][2, 2]))))
        retry = P["final_level_retry"]
        sh = pol.lp("LeftShoulder").copy() if "LeftShoulder" in pol.links else None
        R_b = pol.C["objects"]["bottle"]["radius"]

        def on_table():
            pb_, Rb_ = pol.op("bottle")
            lean_ = math.sqrt(max(0.0, 1.0 - float(Rb_[2, 2]) ** 2))
            return pol.force("bottle", "table") > 0.05 or pb_[2] <= z_T + R_b * lean_ + 0.002
        for k in range(4 if retry else 2):
            if tilt() <= P["final_tilt_max"] and on_table():
                break
            pol.phase = "L_set_level"
            pb_, _ = pol.op("bottle")
            up_p = np.r_[pb_[:2], z_T + 0.015]
            tk = None
            if retry and k >= 1:
                # (opt-in) more reach on each failed try: lean the trunk further and come 2 cm closer to the shoulder
                # (two plain tries ended at 17.6 deg and the released bottle fell into the lap)
                tk = trunk_pose(pol, (P["final_lean"][0] + 0.05 * k, P["final_lean"][1]))
                if sh is not None:
                    d = sh[:2] - up_p[:2]
                    up_p[:2] += 0.02 * k * d / max(float(np.linalg.norm(d)), 1e-9)
                    # stay well on the table: base radius + 3 cm from the front edge (y = 0; the shoulder is in -y,
                    # and three shifts put the base over the edge, w_roll_retry_az25.5: levelled to 0 deg, then fell off)
                    up_p[1] = max(up_p[1], pol.C["objects"]["bottle"]["radius"] + 0.03)
            yield from servo(pol, up_p, up, 0.5, gain_a=0.4, corr0=getattr(pol, "corr", None), trunk=tk)
            yield from hold_bottle(pol, up_p, up, 0.5, gain_a=0.4, corr0=getattr(pol, "corr", None))
            yield from servo(pol, lambda s_: up_p + (np.r_[up_p[:2], z_T - 0.004] - up_p) * s_, up, 0.8,
                             stiff={"L_arm": 0.7}, until=touch, gain_a=0.4, corr0=getattr(pol, "corr", None))
        if not on_table():
            # never let go in the air (a level try whose lowering timed out left it 1-2 cm up; it fell when released)
            pb_, _ = pol.op("bottle")
            yield from servo(pol, np.r_[pb_[:2], z_T - 0.02], up, 1.0, stiff={"L_arm": 0.7}, until=on_table, gain_a=0.4,
                             corr0=getattr(pol, "corr", None))
        pol.log.append((pol.obs["t"], "set_level", round(tilt(), 1), k, bool(on_table())))
        # still leaning: let go straight up (no backing off along the palm normal, which dragged it over)
        pol.release_up = bool(retry and tilt() > P["final_tilt_max"])
    pol.phase = "L_set_down"
    pol.set_pose = (pol.op("bottle")[0].copy(), pol.hand_pose())
    pb, Rb = pol.op("bottle")
    pol.log.append((pol.obs["t"], "set_down", pb.round(4).tolist(), round(math.degrees(math.acos(min(1.0, Rb[2, 2]))), 1)))


def represent(pol: LeftPolicy, p=None, axis=None, hold=None, lift=0.05, until=None):
    """After the pour's set-down (E11): lift the bottle again (upright, `lift` m) and present it at the
    presentation pose for re-screwing, holding it there `hold` s (default present_hold), then until until()."""
    pol.phase = "L_relift"
    if pol.held():
        pol.capture()            # fresh hand -> bottle offset (it drifts over the hold: weld settling, palm creep)
    pb, _ = pol.op("bottle")
    yield from bottle_move(pol, pb + [0, 0, lift], (0, 0, 1), 1.0)
    # the same orientation as the first presentation, twist included: the right hand's twist window is planned in
    # the bottle frame (a 15 deg different twist left a 35 deg window for the screw strokes instead of 100+)
    # held stiffer, with stronger integral action: the right hand's catch and screw strokes pushed the bottle 10-11 mm
    # and the old gains did not pull it back (the type-14 screw pre-grasp at the edge of the right arm's reach)
    P = pol.P
    yield from present(pol, p, axis, hold=hold, until=until, R_bottle=getattr(pol, "present_R", None),
                       gain=P["rescrew_gain"], gain_a=P["rescrew_gain_a"],
                       stiff=None if P["rescrew_stiff"] is None else {"L_arm": P["rescrew_stiff"]})


def set_down_release_home(pol: LeftPolicy, xy=None):
    """Final: set the bottle down upright at xy (default final_xy), let go, return the left hand home."""
    fast = pol.P["final_fast"]             # after E14 the clock is short (E15 / E16 within 120 s)
    P = pol.P
    lv = P["final_level"]
    T_carry = 1.3 if (P["final_carry_slow"] or lv) else 1.1   # 1.1 validated (hold/ seeds); 1.3 opt-in
    # no rest check here: the final carry can arrive tilted, and pushing a tilted bottle down 2 cm left it at 27 deg
    # (setdown2/w_az25, E16 missed); E15 / E16 need the hands off and home, not the bottle resting
    yield from set_down(pol, pol.P["final_xy"] if xy is None else xy,
                        *((T_carry, 0.5 if lv else 0.3, 1.0) if fast else ()), check=False,
                        trunk=trunk_pose(pol, P["final_lean"]) if lv else None, level=lv)
    yield from pol.hold(0.2 if fast else 0.4)
    yield from release_home(pol, *((1.7, 0.35, 0.5) if fast else ()))
    yield from pol.hold(1.0)


def hold_set(pol: LeftPolicy, T=None, until=None):
    """Keep holding the set-down bottle (re-screwing by the right hand)."""
    pol.phase = "L_hold_set"
    yield from pol.hold(pol.P["rescrew_hold"] if T is None else T, until=until)


def release_home(pol: LeftPolicy, T_home=2.2, T_open=0.5, T_away=0.7):
    """Open the hand, back away from the bottle, return the left hand (and trunk) to the t = 0 pose."""
    z_T = pol.C["table"]["z_top"]
    pol.phase = "L_release"
    opn = {**lfing(CYL_OPEN), **lfing(fingers(10, 0.3, 0))}
    if pol.P.get("thumb_unwrap") is not None:
        # take an in-line thumb off the bottle before opening: the whole thumb, pad AND proximal
        # phalanx (abducted, straightened; kinematics: every segment >= 4.8 mm clear). The wrapped proximal phalanx
        # hooks the bottle: the direct path to the open thumb (3.8 mm through it), backing out via the pre-wrap (pad
        # dragged up the body) or lifting only the pad (Thumb2 still on at 17-26 N) each dragged the released bottle
        # 5 cm to the table edge, where it rocked off (wS / wS2 / wS3 az24.5, az25). wS4_az24.5 trace: once the thumb
        # leaves, the fingers opening at full effort (grip 1.0) flick the bottle 5 cm toward the subject (fingertips
        # 16-34 N against a 32 N thumb). So: thumb off and fingers open TOGETHER, gently (grip 0.3, 0.8 s)
        yield from pol.move({**thumb(*pol.P["thumb_unwrap"]), **fingers(10, 0.3, 0)}, max(T_open, 0.8), side="L",
                            grip={k: 0.3 for k in L_GRIPS}, stiff={"L_arm": 1.0})
    yield from pol.move(opn, T_open, grip={k: 1.0 for k in L_GRIPS}, stiff={"L_arm": 1.0})
    p, Rh = pol.hand_pose()
    n_out = -Rh[:, 2]                                 # palm normal (palm = -z): away from the bottle is +z_hand
    away = Rh[:, 2] * 0.05 + np.array([0, 0, 0.03])
    if getattr(pol, "release_up", False):
        # (final_level_retry) a still-leaning bottle: wait until the assist lets it go, then back straight off along
        # the palm normal (no lift: going straight up with the fingers still on it carried it off the table)
        for _ in range(int(round(1.0 * pol.hz))):
            if not pol.held():
                break
            yield pol.action()
        away = Rh[:, 2] * 0.06
    sol, _ = pol.solve("L", [("LeftHand", (0, 0, 0), p + away, 1.0), ("rot", "LeftHand", Rh, 0.3)])
    yield from pol.move(sol, T_away)
    pol.phase = "L_home"
    p1, R1 = pol.hand_pose()
    q_home = pol.q_init
    w_edge = np.array([p1[0] - 0.02, -0.06, z_T + 0.07])
    w_down = np.array([q_home_hand(pol)[0] - 0.04, -0.15, z_T + 0.02])
    R_rise = frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0])
    if not pol.c000:
        # (2026-11-13) down in front of the table edge, behind the resting hand, then forward into the rest: from
        # w_down straight to the rest, SMPL-X neutral's longer fingers caught the table's edge / underside and the hand
        # stayed 3 cm up on it (C8 LeftHandRing4-table 8 s, dev/f1_w)
        h = q_home_hand(pol)
        w_down = np.array([h[0] - 0.02, min(h[1] - 0.10, -0.15), max(h[2] + 0.03, z_T - 0.06)])
    qs = cart_path(pol, [p1, w_edge, w_down], [R1, R_rise, R_rise])
    keys = [i for i, n in enumerate(pol.names) if n.startswith("L_") or n.startswith("Spine")]
    for j, q in enumerate(qs[1:], 1):
        r = j / (len(qs) - 1)
        for i in keys:
            if not any(pol.names[i] == f"L_{a}" for a in ARM):
                q[i] = qs[0][i] + (q_home[i] - qs[0][i]) * r
    qs.append(q_home.copy())
    yield from pol.path(qs, T_home)
    pol.phase = "L_home_hold"


def q_home_hand(pol):
    """The left hand's (wrist) rest position: pol.home_p if set, else c000's (measured), else, for another body,
    measured on its own model at the initial pose."""
    if getattr(pol, "home_p", None) is not None:
        return pol.home_p
    if getattr(pol, "c000", True):
        return np.array([-0.124, -0.178, 0.624])
    k = pol.kin
    k.d.qpos[:] = k.m.key("init").qpos
    k.fk()
    pol.home_p = k.body("LeftHand")[0].copy()
    return pol.home_p


# ---- integration: conditions and the left-hand schedule ------------------------------------------------------------
class Sustained:
    """Callable: True once fn(pol) has been true for >= seconds of episode time (reset when false). Evaluate it every
    tick (the phases' `until` does)."""

    def __init__(self, pol, fn, seconds=0.2):
        self.pol, self.fn, self.s, self.t_on = pol, fn, seconds, None

    def __call__(self):
        t = self.pol.obs["t"]
        if not self.fn(self.pol):
            self.t_on = None
            return False
        if self.t_on is None:
            self.t_on = t
        return t - self.t_on >= self.s - 1e-9


def _touching(pol, prefix, obj, thr=0.5):
    return {k for k, f in pol.hand_forces("R" if prefix == "Right" else "L", obj).items() if f >= thr}


def cap_on_table(pol) -> bool:
    """Cap off the thread, resting on the table top (its base within 5 mm of it), no hand touching it (~E7)."""
    if pol.obs["extra"].get("cap_thread_engaged", 1.0) >= 0.5:
        return False
    cp, _ = pol.op("cap")
    v = np.asarray(pol.obs["obj_vel"][pol.objs.index("cap")][:3])
    return (abs(cp[2] - pol.C["table"]["z_top"]) < 0.005 and float(np.linalg.norm(v)) < 0.01
            and not _touching(pol, "Right", "cap", 0.05) and not _touching(pol, "Left", "cap", 0.05))


def cup_grasped(pol) -> bool:
    """Right palm + thumb + >= 2 long fingers on the cup at >= 0.5 N (~E8's grasp; sustain it with Sustained)."""
    t = _touching(pol, "Right", "cup")
    fingers = sum(any(l.startswith(f"RightHand{n}") for l in t) for n in ("Index", "Middle", "Ring", "Pinky"))
    return "RightHand" in t and any(l.startswith("RightHandThumb") for l in t) and fingers >= 2


def cup_released(pol) -> bool:
    """No right-hand link on the cup (~E12 with Sustained 0.2 s)."""
    return not _touching(pol, "Right", "cup", 0.05)


def cap_seated(pol) -> bool:
    """Cap on the thread within ~3 deg of seated and the right hand off it (~E14, then the R hand let go)."""
    ex = pol.obs["extra"]
    return (ex.get("cap_thread_engaged", 0.0) >= 0.5 and ex.get("cap_thread_angle", 9.0) <= D(3)
            and not _touching(pol, "Right", "cap", 0.05))


def left_schedule(pol: LeftPolicy, *, present_hold=None, rescrew_hold=None, cap_off=None, cup_grasped_fn=None,
                  cup_released_fn=None, cap_seated_fn=None, max_wait=120.0):
    """The whole left-hand storyline, with the conductor's hooks (callables of no arguments, polled every tick; None
    = do not wait). Trunk: the grasp lean (lean1/lean2) ramps out during present(); upright while unscrewing; the
    pour lean (pour_lean) ramps in once cap_off() holds (cap on the table) and out during represent().
      grasp_lift -> present (hold >= present_hold, then until cap_off) -> lean in -> hold until cup_grasped_fn
      -> pour -> set_down (E11) -> hold until cup_released_fn -> represent (lean out; hold >= rescrew_hold, then until
      cap_seated_fn) -> set_down_release_home"""
    P = pol.P
    yield from grasp_lift(pol)
    pp, pa = np.asarray(P["present_p"], float), np.asarray(P["present_axis"], float)
    yield from present(pol, hold=present_hold, until=cap_off, max_wait=max_wait)
    pp = pp + [0, 0, P["raise_after_cap"]]           # the cap is off: bottle 2 cm higher (table margin under the lean)
    if P["pour_lean"] is not None:
        yield from lean(pol, P["pour_lean"], 2.0, p=pp, axis=pa)
    else:                                             # the conductor's cup phase leans the trunk: raise first
        pol.phase = "L_raise"
        yield from bottle_move(pol, pp, pa, 0.8)
        yield from hold_bottle(pol, pp, pa, 0.4)
    pol.raised = True
    if cup_grasped_fn is not None:
        pol.phase = "L_wait_cup"
        yield from hold_bottle(pol, pp, pa, max_wait, until=cup_grasped_fn)
    yield from pour(pol)
    yield from set_down(pol)
    yield from hold_set(pol, 0.8)
    if cup_released_fn is not None:
        yield from hold_set(pol, max_wait, until=cup_released_fn)
    yield from represent(pol, hold=P["rescrew_hold"] if rescrew_hold is None else rescrew_hold, until=cap_seated_fn,
                         )
    yield from set_down_release_home(pol)


# ---- demo ------------------------------------------------------------------------------------------------------------
PHASES = ("grasp", "present", "pour", "set", "release")


class Policy(LeftPolicy):
    """All left-hand phases from t = 0 (run with the CapOff scaffold so the pour has an open bottle). Resume-aware:
    on a snapshot start, `start_phase` (kw or --set) says where to pick up (default: from the snapshot time)."""

    def __init__(self, info, **kw):
        dev = dict(info.get("dev_args") or {})
        kw = {**kw, **{k: v for k, v in dev.items() if k != "start_phase"}}
        self.start_phase = kw.pop("start_phase", dev.get("start_phase"))
        super().__init__(info, **kw)

    def resume(self):
        """First tick of a resumed run: continue from the commanded targets / channels in force."""
        o = self.obs
        self.tgt, self.stiff, self.grip = o["targets"].copy(), o["stiffness"].copy(), o["grip"].copy()
        if self.held():
            self.capture()

    def run(self):
        start = self.info.get("start")
        ph = self.start_phase or ("grasp" if start is None else "present" if start["t"] < 12 else "pour")
        if start is None:
            self.home_p = self.hand_pose()[0]
        else:
            self.resume()
        i = PHASES.index(ph)
        if self.P.get("script") == "present":          # presentation check: grasp, present, hold, report
            yield from grasp_lift(self)
            yield from present(self)
            return
        if i == 0:
            # left-only demo with the CapOff scaffold: cap_off holds from the start, no right hand on the cup
            yield from left_schedule(self, cap_off=Sustained(self, cap_on_table, 0.2))
            return
        if i <= 1:
            yield from present(self)
        if i <= 2:
            yield from pour(self)
        if i <= 3:
            yield from set_down(self)
            yield from hold_set(self, 1.0)
            yield from represent(self, hold=self.P["rescrew_hold"])
        yield from set_down_release_home(self)

if __name__ == "__main__":
    import argparse
    import json
    from hoigenbench.agents.reference.assisted.devtools import CapOff, run
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="results/assist_dev/left/demo")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--no-water", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--save-at", type=str, default=None)
    ap.add_argument("--start", type=str, default=None)
    ap.add_argument("--set", action="append", default=[], help="key=json value (Policy kw)")
    ap.add_argument("--assist", type=str, default=None, help="assist config as JSON (ASSIST_DEFAULTS keys)")
    a = ap.parse_args()
    kw = {}
    for s in a.set:
        k, v = s.split("=", 1)
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
    pols = []

    def make(info):
        p = Policy(info, **kw)
        pols.append(p)
        return p
    res = run(make, a.out, seconds=a.seconds, no_water=a.no_water, scaffolds=[CapOff()], video=a.video,
              assist=json.loads(a.assist) if a.assist else True,
              save_at=[float(x) for x in a.save_at.split(",")] if a.save_at else None, start=a.start)
    print("error:", res.get("error"))
    print("events:", {k: v for k, v in res["events"].items() if v is not None})
    print("items:", res["items"], "total:", res["total"])
    for l in pols[0].log:
        if l[1] != "ik":
            print(l)
    print("pour:", pols[0].pour_log)
