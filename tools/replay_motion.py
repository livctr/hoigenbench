"""Replay a compact motion (motions/<task>.npz) kinematically in the task's MuJoCo scene.

    python tools/replay_motion.py motions/drink_water.npz --check            # forward-kinematics check
    MUJOCO_GL=egl python tools/replay_motion.py motions/drink_water.npz --video drink_water.mp4 [--azimuth 270]
    python tools/replay_motion.py motions/drink_water.npz --view             # interactive viewer (needs a display)

The scene is built from tasks/<task>/ (hoigenbench.sim.scene.build_scene), which needs the SMPL-X body generated
locally (docs/MOTIONS.md). No physics is stepped: every frame writes the body's root and hinge angles, the free objects'
poses and the articulated object joints into qpos and runs mj_kinematics. Cloth, cables and particles stay at their
start state (their vertices are in the raw logs; motions keep only a vertex subset).

--check compares the forward kinematics of the stored qpos with the stored link and object poses. The logged poses are
MuJoCo's xpos / xquat after mj_step, i.e. the kinematics of the state one physics step (sim_dt) before the frame's
qpos; the check reports the residual both as stored and with qpos moved back by sim_dt (linear interpolation towards
the previous frame).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hoigenbench.motion_io import Motion, load_motion  # noqa: E402


class KinematicReplay:
    """Writes a Motion's frames into a compiled task scene (MuJoCo model + data) by name."""

    def __init__(self, motion: Motion, scene=None):
        import mujoco

        from hoigenbench.sim.scene import build_scene
        from hoigenbench.tasks import load_task

        self.mj = mujoco
        self.m = motion
        self.scene = scene if scene is not None else build_scene(load_task(motion.task))
        M = self.model = self.scene.model
        self.data = mujoco.MjData(M)
        self.data.qpos[:] = self.scene.pose_qpos
        jid = lambda n: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, n)            # noqa: E731
        self.joint_adr = np.array([M.jnt_qposadr[jid(n)] for n in motion.joint_names])
        hips = M.body(motion.link_names[0]).id
        self.root_adr = int(M.jnt_qposadr[M.body_jntadr[hips]])
        self.link_body = np.array([M.body(n).id for n in motion.link_names])
        # objects: the scene's logged frame of each object (Scene.object_body; it can be a fixed child of the
        # same-named body, e.g. a door's handle). A frame on a free body (itself or through joint-less children) sets
        # that body's free joint: free pose = logged pose * (pose of the frame in the free body)^-1.
        mujoco.mj_kinematics(M, self.data)
        d = self.data
        sc_index = {n: i for i, n in enumerate(self.scene.object_names)}
        self.obj_body = {}                                 # motion object index -> body id
        self.free = []                                     # (object index, qpos address, rel pos, rel quat)
        for i, n in enumerate(motion.object_names):
            if n not in sc_index:
                continue
            b = x = int(self.scene.object_body[sc_index[n]])
            self.obj_body[i] = b
            while M.body_parentid[x] != 0 and M.body_jntnum[x] == 0:
                x = int(M.body_parentid[x])
            if M.body_parentid[x] == 0 and M.body_jntnum[x] == 1 and \
                    int(M.jnt_type[M.body_jntadr[x]]) == int(mujoco.mjtJoint.mjJNT_FREE):
                qi, rp, rq = np.zeros(4), np.zeros(3), np.zeros(4)
                mujoco.mju_negQuat(qi, d.xquat[x])
                mujoco.mju_rotVecQuat(rp, d.xpos[b] - d.xpos[x], qi)
                mujoco.mju_mulQuat(rq, qi, d.xquat[b])
                self.free.append((i, int(M.jnt_qposadr[M.body_jntadr[x]]), rp, rq))
        # articulated object joints: extra/<name>_q -> the only hinge / slide joint between the logged frame of object
        # <name> and the world; else the scene joint <name>, <name>_hinge / _slide / _joint, or the only hinge / slide
        # joint whose name starts with / contains <name>
        names = [mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(M.njnt)]
        hs = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        taken = {int(jid(n)) for n in motion.joint_names}
        self.obj_joints, self.unmatched = [], []          # (column, qpos address), [name]
        for c, base in enumerate(motion.obj_joint_names):
            chain = []
            if base in motion.object_names and motion.object_names.index(base) in self.obj_body:
                x = self.obj_body[motion.object_names.index(base)]
                while x > 0:
                    chain += [j for j in range(M.body_jntadr[x], M.body_jntadr[x] + M.body_jntnum[x])
                              if int(M.jnt_type[j]) in hs]
                    x = int(M.body_parentid[x])
            cand = (chain if len(chain) == 1 else []) or \
                   [j for j, n in enumerate(names) if n == base] or \
                   [j for j, n in enumerate(names) if n in (base + "_hinge", base + "_slide", base + "_joint")] or \
                   [j for j, n in enumerate(names) if n.startswith(base) and int(M.jnt_type[j]) in hs] or \
                   [j for j, n in enumerate(names) if base in n and int(M.jnt_type[j]) in hs]
            cand = [j for j in cand if j not in taken]
            if len(cand) == 1:
                self.obj_joints.append((c, int(M.jnt_qposadr[cand[0]])))
                taken.add(cand[0])
            else:
                self.unmatched.append(base)
        # logged object frames fully placed by the writes above (every joint between the body and the world is set)
        set_adr = {a for _, a, _, _ in self.free} | {a for _, a in self.obj_joints}
        self.placed = []
        for i, b in self.obj_body.items():
            ok, x = True, b
            while x > 0 and ok:
                ok = all(int(M.jnt_qposadr[j]) in set_adr
                         for j in range(M.body_jntadr[x], M.body_jntadr[x] + M.body_jntnum[x]))
                x = int(M.body_parentid[x])
            if ok:
                self.placed.append(i)

    def set_frame(self, k: int, back_s: float = 0.0) -> None:
        """Write frame k into qpos and run mj_kinematics; back_s > 0 moves the state back by back_s seconds
        (linear interpolation towards frame k - 1; quaternions renormalised)."""
        m, d = self.m, self.data
        w = 0.0
        if back_s > 0 and k > 0:
            w = min(1.0, back_s / max(1e-9, float(m.t[k] - m.t[k - 1])))
        lerp = lambda a: (1 - w) * a[k].astype(np.float64) + w * a[k - 1 if k else 0].astype(np.float64)  # noqa: E731
        d.qpos[self.joint_adr] = lerp(m.qpos)
        q = lerp(m.root_quat)
        d.qpos[self.root_adr:self.root_adr + 7] = np.concatenate([lerp(m.root_pos), q / np.linalg.norm(q)])
        op, oq = lerp(m.obj_pos), lerp(m.obj_quat)
        for i, a, rp, rq in self.free:
            q, ri, off = np.zeros(4), np.zeros(4), np.zeros(3)
            self.mj.mju_negQuat(ri, rq)
            self.mj.mju_mulQuat(q, oq[i] / np.linalg.norm(oq[i]), ri)
            self.mj.mju_rotVecQuat(off, rp, q)
            d.qpos[a:a + 7] = np.concatenate([op[i] - off, q])
        for c, a in self.obj_joints:
            d.qpos[a] = lerp(m.obj_joint_q)[c]
        self.mj.mj_kinematics(self.model, d)


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Rotation angle (rad) between unit quaternions (..., 4)."""
    dot = np.abs(np.sum(q1 * q2, axis=-1)) / (np.linalg.norm(q1, axis=-1) * np.linalg.norm(q2, axis=-1))
    return 2 * np.arccos(np.clip(dot, -1.0, 1.0))


def fk_check(rp: KinematicReplay, sim_dt: float, stride: int = 1) -> dict:
    """Max / median / p99 link-position error (mm) and link-orientation error (deg) of FK(qpos) against the stored
    link poses, as stored and moved back by sim_dt; plus the positions of the object frames the replay places (free
    objects and parts on matched object joints)."""
    m, d = rp.m, rp.data
    out = {}
    for label, back in (("same_frame", 0.0), ("minus_sim_dt", sim_dt)):
        ep, eq, eo = [], [], []
        for k in range(1, m.T, stride):
            rp.set_frame(k, back)
            ep.append(np.linalg.norm(d.xpos[rp.link_body] - m.link_pos[k], axis=1))
            eq.append(quat_angle(d.xquat[rp.link_body], m.link_quat[k].astype(np.float64)))
            if rp.placed:
                ids = rp.placed
                eo.append(np.linalg.norm(d.xpos[[rp.obj_body[i] for i in ids]] - m.obj_pos[k, ids], axis=1))
        ep, eq = np.concatenate(ep) * 1e3, np.degrees(np.concatenate(eq))
        r = {"link_pos_mm": {"max": float(ep.max()), "p99": float(np.percentile(ep, 99)),
                             "median": float(np.median(ep))},
             "link_rot_deg": {"max": float(eq.max()), "p99": float(np.percentile(eq, 99)),
                              "median": float(np.median(eq))}}
        if eo:
            eo = np.concatenate(eo) * 1e3
            r["obj_pos_mm"] = {"max": float(eo.max()), "p99": float(np.percentile(eo, 99)),
                               "median": float(np.median(eo))}
        out[label] = r
    out["objects_checked"] = [m.object_names[i] for i in rp.placed]
    out["unmatched_object_joints"] = rp.unmatched
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("motion", help="motions/<task>.npz")
    ap.add_argument("--check", action="store_true", help="forward-kinematics check against the stored link poses")
    ap.add_argument("--stride", type=int, default=1, help="--check: every n-th frame")
    ap.add_argument("--video", default="", help="write an mp4 (offscreen; MUJOCO_GL=egl on headless machines)")
    ap.add_argument("--camera", default="", help="a named scene camera (default: a free camera on the subject)")
    ap.add_argument("--azimuth", type=float, default=315.0, help="free camera azimuth (deg; 270 = from the front)")
    ap.add_argument("--elevation", type=float, default=-20.0)
    ap.add_argument("--distance", type=float, default=2.6)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--view", action="store_true", help="play in the interactive MuJoCo viewer")
    ap.add_argument("--frames", default="", help="--video / --view: a frame range a:b (default: all)")
    a = ap.parse_args(argv)
    mo = load_motion(a.motion)
    rp = KinematicReplay(mo)
    print(f"{mo.task}: {mo.T} frames at {mo.fps:g} fps ({mo.duration_s:.1f} s); free objects "
          f"{[mo.object_names[i] for i, *_ in rp.free]}; object joints matched {len(rp.obj_joints)}, "
          f"unmatched {rp.unmatched}")
    if a.check:
        import json
        res = fk_check(rp, float(mo.meta["source"]["sim_dt"]), a.stride)
        print(json.dumps(res, indent=1))
    lo, hi = (int(x) if x else None for x in (a.frames.split(":") + [""])[:2]) if a.frames else (None, None)
    frames = range(mo.T)[lo:hi]
    if a.video:
        import imageio.v2 as imageio
        import mujoco
        r = mujoco.Renderer(rp.model, a.height, a.width)
        cam = a.camera or mujoco.MjvCamera()
        if not a.camera:
            cam.lookat[:] = mo.root_pos[0] + np.array([0.0, 0.3, 0.0])
            cam.distance, cam.azimuth, cam.elevation = a.distance, a.azimuth, a.elevation
        with imageio.get_writer(a.video, fps=mo.fps) as w:
            for k in frames:
                rp.set_frame(k)
                r.update_scene(rp.data, camera=cam)
                w.append_data(r.render())
        print(f"wrote {a.video}")
    if a.view:
        import time

        import mujoco.viewer
        with mujoco.viewer.launch_passive(rp.model, rp.data) as v:
            for k in frames:
                if not v.is_running():
                    break
                t0 = time.time()
                rp.set_frame(k)
                v.sync()
                time.sleep(max(0.0, 1.0 / mo.fps - (time.time() - t0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
