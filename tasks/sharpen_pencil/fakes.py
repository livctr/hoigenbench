"""Synthetic sharpen_pencil logs for the rubric tests (no simulator), on tests/fixtures/synth.py's kinematics: SOMA link
names, min-jerk keyframe tracks, contact records injected with points on the objects. The scene constants come from
the real builders (hoigenbench/sim/objects/a5_desk.py), so the fakes see the same bore, pencil and cup numbers as a
simulated run.

    log = null_log()                 # hands on the lap, nothing moves
    log = success_log()              # take the pencil, hold the sharpener, insert, 8 turns, return both, hands home
    log = success_log(turn="outside")  # exploits / targeted failures: see the keyword arguments and EXPLOITS

A5Synth (below) is generic: other tasks import it with their own objects and constants.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_TESTS = Path(__file__).resolve().parents[2] / "tests"
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))
from fixtures.synth import HZ, I4, LINKS, PARENTS, Synth, frame_q, track  # noqa: E402

from hoigenbench.log import Log  # noqa: E402
from hoigenbench.rubric import signals as S  # noqa: E402
from hoigenbench.sim.objects import a5_desk as A  # noqa: E402
from hoigenbench.sim.objects.base import BuildContext  # noqa: E402

Z_T = 0.74
FURN = ["table", "chair", "floor"]


def seated_constants(task: str) -> dict:
    return {"task": task, "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": -9.81},
            "table": {"entity": "table", "z_top": Z_T, "thickness": 0.03,
                      "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]},
            "chair": {"entity": "chair", "z_seat": 0.40,
                      "seat_polygon": [[-0.23, -0.545], [0.23, -0.545], [0.23, -0.095], [-0.23, -0.095]]},
            "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.2, "stature_m": 1.729},
            "objects": {}}


class A5Synth(Synth):
    """Synth with a task's own objects / entities and no particles."""

    def __init__(self, duration_s: float, C: dict, objects: list[str], hz: int = HZ):
        self.hz, self.C, self.OBJ = hz, C, list(objects)
        self.ENT = LINKS + self.OBJ + FURN
        self.T = int(round(duration_s * hz))
        self.t = np.arange(self.T) / hz
        self.link_pos = np.zeros((self.T, len(LINKS), 3))
        self.link_quat = np.tile(I4, (self.T, len(LINKS), 1))
        self.obj_pos = np.zeros((self.T, len(self.OBJ), 3))
        self.obj_quat = np.tile(I4, (self.T, len(self.OBJ), 1))
        self.root_pos = np.zeros((self.T, 3))
        self.root_quat = np.tile(I4, (self.T, 1))
        self._rec = []
        self.extra: dict[str, np.ndarray] = {}
        self.policy_end_frame = self.T - hz
        self._rest_body()

    def oi(self, name):
        return self.OBJ.index(name)

    def contact(self, a, b, frames, points, normals, force=5.0, depth=0.0005):
        frames = np.asarray(frames, dtype=np.int64)
        if frames.size == 0:
            return
        n = len(frames)
        points = np.broadcast_to(np.asarray(points, float), (n, 3))
        normals = np.broadcast_to(np.asarray(normals, float), (n, 3))
        ia, ib = self.ENT.index(a), self.ENT.index(b)
        if ia > ib:
            ia, ib, normals = ib, ia, -normals
        self._rec.append((frames, np.full(n, ia), np.full(n, ib), np.broadcast_to(force, (n,)).astype(float),
                          points, normals, np.broadcast_to(depth, (n,)).astype(float)))

    def local_contact(self, link, obj, frames, local_pt, local_n, force=2.0, frame_obj=None):
        """link touches entity obj at a point fixed in the frame of object frame_obj (default obj); local_n = the
        normal from the link INTO the entity, in that frame."""
        frames = np.asarray(frames, dtype=np.int64)
        if frames.size == 0:
            return
        p, q = self.obj(frame_obj or obj)
        n = len(frames)
        pts = p[frames] + S.qrot(q[frames], np.broadcast_to(np.asarray(local_pt, float), (n, 3)))
        nrm = S.qrot(q[frames], np.broadcast_to(np.asarray(local_n, float), (n, 3)))
        self.contact(link, obj, frames, pts, nrm, force)

    def body_rest_contacts(self, rest: dict[str, np.ndarray]):
        allf = np.arange(self.T)
        zs = self.C["chair"]["z_seat"]
        self.contact("Hips", "chair", allf, np.c_[self.root_pos[:, :2], np.full(self.T, zs)], [0, 0, -1.0], 280.0)
        for s in ("Left", "Right"):
            th = self.link_pos[:, self.li(f"{s}Leg")]
            self.contact(f"{s}Leg", "chair", allf, np.c_[th[:, :2] + [0, 0.15], np.full(self.T, zs)], [0, 0, -1.0], 120.0)
            ft = self.link_pos[:, self.li(f"{s}Foot")]
            self.contact(f"{s}Foot", "floor", allf, np.c_[ft[:, :2], np.zeros(self.T)], [0, 0, -1.0], 90.0)
        for side, s in (("L", "Left"), ("R", "Right")):
            f = np.flatnonzero(rest[side])
            hp = self.link_pos[f, self.li(f"{s}Hand")]
            self.contact(f"{s}Hand", f"{s}Leg", f, hp - [0, 0, 0.02], [0, 0, -1.0], 4.0)

    def build(self) -> Log:
        if self._rec:
            cols = [np.concatenate([r[k] for r in self._rec]) for k in range(7)]
            order = np.lexsort((cols[2], cols[1], cols[0]))
            cols = [c[order] for c in cols]
        else:
            cols = [np.zeros(0, np.int32), np.zeros(0, np.int16), np.zeros(0, np.int16), np.zeros(0),
                    np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)]
        J = 3 * (len(LINKS) - 1)
        arrays = {"t": self.t.astype(np.float64), "qpos": np.zeros((self.T, J), np.float32),
                  "root_pos": self.root_pos.astype(np.float32), "root_quat": self.root_quat.astype(np.float32),
                  "link_pos": self.link_pos.astype(np.float32), "link_quat": self.link_quat.astype(np.float32),
                  "obj_pos": self.obj_pos.astype(np.float32), "obj_quat": self.obj_quat.astype(np.float32),
                  "contact_frame": cols[0].astype(np.int32), "contact_a": cols[1].astype(np.int16),
                  "contact_b": cols[2].astype(np.int16), "contact_force": cols[3].astype(np.float32),
                  "contact_point": cols[4].astype(np.float32), "contact_normal": cols[5].astype(np.float32),
                  "contact_depth": cols[6].astype(np.float32)}
        for k, v in self.extra.items():
            arrays[f"extra/{k}"] = np.asarray(v, np.float64)
        meta = {"control_hz": self.hz, "joint_names": [f"{l}_{a}" for l in LINKS[1:] for a in "xyz"],
                "joint_ranges": [[-2.0, 2.0]] * J, "link_names": LINKS, "link_parents": PARENTS,
                "object_names": self.OBJ, "entity_names": self.ENT, "particle_entity": None,
                "policy_end_frame": int(self.policy_end_frame), "n_frames": self.T, "wall_time_s": 1.0,
                "realtime_factor": 1.0, "subject": dict(self.C["subject"]), "error": None}
        return Log(arrays, meta, self.C)


# ---- sharpen_pencil scene ------------------------------------------------------------------------------------------
CUP_XY = (0.20, 0.24)
SH_XY = (-0.12, 0.20)
IN_CUP = {"xy": list(CUP_XY), "inner_radius": 0.035, "floor": 0.005, "rim": 0.105, "lean_deg_dir": -90.0}
OBJECTS = ["pen_cup", "pencil", "sharpener"]


def constants() -> dict:
    C = seated_constants("sharpen_pencil")
    ctx = BuildContext(table_top_z=Z_T)
    C["objects"].update(A.build_pen_cup("pen_cup", {}, ctx).constants)
    C["objects"].update(A.build_hex_pencil("pencil", {"in_cup": IN_CUP}, ctx).constants)
    C["objects"].update(A.build_pencil_sharpener_bore("sharpener", {}, ctx).constants)
    return C


def pencil_start():
    d = A.pencil_dims({})
    return A.pencil_pose_in_cup(d, IN_CUP, Z_T)


def _static(sy: A5Synth):
    sy.set_obj("pen_cup", [CUP_XY[0], CUP_XY[1], Z_T], I4)
    p0, q0 = pencil_start()
    sy.set_obj("pencil", p0, q0)
    sy.set_obj("sharpener", [SH_XY[0], SH_XY[1], Z_T], I4)


def null_log(duration_s: float = 20.0) -> Log:
    sy = A5Synth(duration_s, constants(), OBJECTS)
    _static(sy)
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    sy.on_table("pen_cup", allf, sy.obj("pen_cup")[0], 2.5)
    sy.on_table("sharpener", allf, sy.obj("sharpener")[0], 0.2)
    sy.contact("pencil", "pen_cup", allf, sy.obj("pencil")[0], [0, 0, -1.0], 0.05)
    return sy.build()


def success_log(*, revs: float = 8.0, turn: str = "pencil", push: float = 4.0, sense: int = 1, back_first=False,
                hold_sharpener=True, return_to="cup", slow: float = 1.0, drop=False, left_touches_pencil=False,
                no_return_hands=False, duration_s: float | None = None) -> Log:
    """turn: "pencil" (fingers roll the pencil), "sharpener" (the left hand turns the sharpener instead), "outside"
    (the pencil turns next to the sharpener, never inserted), "none" (held in, never turned), "wiggle" (+-34 deg at
    2.5 Hz, zero net), "ratchet_unloaded" / "ratchet_out" (60 deg forward strokes under load, each undone
    by a back-stroke with the push released / with the point drawn out of the cone), "stroked" (270 deg forward
    strokes with still re-grip pauses: legitimate, 7.3 net turns).
    push: N between pencil and sharpener while turning. sense: +1 cutting, -1 reverse. back_first: the back end goes
    in. hold_sharpener False: the sharpener stays on the desk, unheld. return_to: "cup" | "table". slow: time scale.
    drop: the pencil falls on the desk while carried. left_touches_pencil: the left hand also holds the pencil."""
    k = slow
    T_end = 26.0 * k
    sy = A5Synth(max(T_end + 4.0, duration_s or 0.0), constants(), OBJECTS)
    _static(sy)
    C = sy.C
    P, Sh = C["objects"]["pencil"], C["objects"]["sharpener"]
    L, af = P["length"], P["across_flats"]
    bore = Sh["bore"]
    t = sy.t
    p0, q0 = pencil_start()
    # ---- sharpener: lifted by the left hand to in front of the body, hole facing right
    sh0 = np.array([SH_XY[0], SH_XY[1], Z_T])
    sh_up = np.array([-0.03, 0.16, 0.845])
    q_sh = I4
    if hold_sharpener:
        ps, qs = track(t, [(3.0 * k, sh0, q_sh), (4.5 * k, sh_up, q_sh), (16.0 * k, sh_up, q_sh),
                           (17.5 * k, sh0, q_sh)])
    else:
        sh_up = sh0
        ps, qs = np.tile(sh0, (sy.T, 1)), np.tile(q_sh, (sy.T, 1))
    open_w = sh_up + np.asarray(bore["opening_local"])            # opening in world (sharpener unrotated)
    b = np.array([-1.0, 0, 0])
    a_ = math.radians(bore["cone_half_deg"])
    rho = P["tip_radius"]
    seat = bore["guide_end_depth"] + (bore["radius"] - rho / math.cos(a_)) / math.tan(a_) + rho   # point depth
    # pencil frame when horizontal, point to -x: yaw 180 deg (local +x -> world -x)
    q_h = np.array([0.0, 0.0, 0.0, 1.0])
    if back_first:
        q_h = I4                                                   # point to +x: the back end faces the hole
    def centre_for_tip_depth(dep, q):
        ax = S.qrot(q, np.array([1.0, 0, 0]))
        tip_loc = np.array([L / 2, 0, 0]) if not back_first else np.array([-L / 2, 0, 0])
        end_pt = open_w + b * dep                                  # where the inserted end sits
        return end_pt - S.qrot(q, tip_loc)
    c_out = centre_for_tip_depth(-0.03, q_h)                       # point 3 cm outside the opening
    c_in = centre_for_tip_depth(seat, q_h) if turn != "outside" else c_out + [0.0, -0.05, 0.0]
    lift = p0 + np.array([0.0, -0.02, 0.12])
    keys = [(2.6 * k, p0, q0), (4.0 * k, lift, q0), (5.5 * k, c_out, q_h), (6.5 * k, c_in, q_h),
            (14.5 * k, c_in, q_h), (15.5 * k, c_out, q_h), (17.0 * k, lift, q0)]
    if return_to == "cup":
        keys.append((18.0 * k, p0, q0))
    else:
        p_tab = np.array([0.30, 0.15, Z_T + af / 2])
        keys.append((18.0 * k, p_tab, q_h))
    pp, pq = track(t, keys)
    # turning: rotate the pencil about the bore axis (pencil +x = world -x, so about its own +x) in [6.5, 14.5]
    m_turn = (t >= 6.5 * k) & (t < 14.5 * k)
    back = np.zeros(sy.T, bool)                                    # back-stroke frames (wiggle / ratchet fakes)
    if turn in ("pencil", "outside", "sharpener", "wiggle", "ratchet_unloaded", "ratchet_out", "stroked") and revs > 0:
        u = np.clip((t - 6.5 * k) / (8.0 * k), 0, 1)
        ang = sense * revs * 2 * np.pi * u
        tt = np.clip(t - 6.5 * k, 0, 7.8 * k)
        if turn == "wiggle":
            # probe: +-34 deg at 2.5 Hz for 7.8 s, zero net rotation
            ang = math.radians(34.0) * np.sin(2 * np.pi * 2.5 / k * tt)
        elif turn in ("ratchet_unloaded", "ratchet_out", "stroked"):
            # forward strokes of 0.4 s (60 deg; stroked 270 deg); then 0.4 s back (ratchets: unloaded / drawn out of
            # the cone) or 0.4 s still while the fingers re-grip (stroked: a legitimate way to sharpen)
            ph = (tt / k) % 0.8
            fwd = np.minimum(ph, 0.4) / 0.4
            n_done = np.floor((tt / k) / 0.8)
            if turn == "stroked":
                ang = sense * math.radians(270.0) * (n_done + fwd)         # 9.75 strokes = 7.3 turns
            else:
                ang = sense * math.radians(60.0) * np.where(ph < 0.4, fwd, 1.0 - (ph - 0.4) / 0.4)
                back = m_turn & (ph >= 0.4)
        if back_first:
            ang = -ang
        if turn == "sharpener":
            # the sharpener turns the opposite way about the bore axis (through the opening); the pencil keeps its
            # roll, so the relative turn is the same
            rot = np.array([S.qaxis(b, -a) for a in ang])
            sel = (t >= 6.5 * k) & (t < 16.0 * k)
            ps = np.where(sel[:, None], open_w + S.qrot(rot, ps - open_w), ps)
            qs = np.where(sel[:, None], S.qmul(rot, qs), qs)
        else:
            rot = np.array([S.qaxis([1.0, 0, 0], a) for a in ang])  # about the pencil's own axis (body frame)
            sel = (t >= 6.5 * k) & (t < 17.0 * k)
            pq = np.where(sel[:, None], S.qmul(pq, rot), pq)
            # afterwards the pencil keeps its turned roll until it is back in the cup (the slerp target is q0)
    if turn == "ratchet_out":
        pp = np.where(back[:, None], pp - b * 0.015, pp)            # the point drawn 15 mm out of the cone
    if drop:
        md = (t >= 4.2 * k) & (t < 5.0 * k)
        pp = np.where(md[:, None], np.array([0.12, 0.12, Z_T + af / 2]), pp)
    sy.set_obj("pencil", pp, pq)
    sy.set_obj("sharpener", ps, qs)
    # ---- hands
    g_loc = np.array([-L / 2 + 0.07, 0.0, 0.0])                    # pencil-frame grip point
    hp_g = pp + S.qrot(pq, np.broadcast_to(g_loc, pp.shape))
    rq = frame_q([0, 1, 0], [-1, 0, 0])
    r_rest = sy.HAND_REST["R"]
    r_on = (t >= 2.5 * k) & (t < 18.0 * k)
    rh = np.where(r_on[:, None], hp_g + [0.0, -0.03, 0.02], r_rest)
    pre = (t >= 1.0 * k) & (t < 2.5 * k)
    rp_reach, _ = track(t, [(1.0 * k, r_rest, rq), (2.5 * k, hp_g[int(2.5 * k * sy.hz)] + [0, -0.03, 0.02], rq)])
    rh = np.where(pre[:, None], rp_reach, rh)
    post = t >= 18.0 * k
    end_r = rh[int(18.0 * k * sy.hz) - 1]
    rp_home, _ = track(t, [(18.2 * k, end_r, rq), (20.0 * k, r_rest, rq)])
    if no_return_hands:
        rp_home = np.tile(end_r, (sy.T, 1))
    rh = np.where(post[:, None], rp_home, rh)
    sy.set_hand("R", rh, np.tile(rq, (sy.T, 1)))
    lq = frame_q([0, 1, 0], [1, 0, 0])
    l_rest = sy.HAND_REST["L"]
    if hold_sharpener:
        lgrip = ps + [0.0, -0.03, 0.03]
        lh = np.where(((t >= 3.0 * k) & (t < 17.5 * k))[:, None], lgrip, l_rest)
        lr, _ = track(t, [(1.5 * k, l_rest, lq), (3.0 * k, lgrip[int(3.0 * k * sy.hz)], lq)])
        lh = np.where(((t >= 1.5 * k) & (t < 3.0 * k))[:, None], lr, lh)
        ll, _ = track(t, [(17.7 * k, lgrip[int(17.5 * k * sy.hz) - 1], lq), (19.5 * k, l_rest, lq)])
        if no_return_hands:
            ll = np.tile(lgrip[int(17.5 * k * sy.hz) - 1], (sy.T, 1))
        lh = np.where((t >= 17.5 * k)[:, None], ll, lh)
    else:
        lh = np.tile(l_rest, (sy.T, 1))
    sy.set_hand("L", lh, np.tile(lq, (sy.T, 1)))
    # ---- contacts
    r_rest_m = (t < 1.0 * k) | (t >= 20.0 * k) if not no_return_hands else (t < 1.0 * k)
    l_rest_m = ((t < 1.5 * k) | (t >= 19.5 * k)) if hold_sharpener else np.ones(sy.T, bool)
    if no_return_hands:
        l_rest_m = (t < 1.5 * k) if hold_sharpener else np.ones(sy.T, bool)
    sy.body_rest_contacts({"R": r_rest_m, "L": l_rest_m})
    allf = np.arange(sy.T)
    sy.on_table("pen_cup", allf, sy.obj("pen_cup")[0], 2.5)
    fr = lambda a, b_: sy.fr(a * k, b_ * k)
    # pencil in the cup at the start / end
    sy.contact("pencil", "pen_cup", fr(0, 2.9), pp[fr(0, 2.9)], [0, 0, -1.0], 0.05)
    if return_to == "cup":
        sy.contact("pencil", "pen_cup", fr(17.95, 1e6), pp[fr(17.95, 1e6)], [0, 0, -1.0], 0.05)
    else:
        sy.on_table("pencil", fr(17.95, 1e6), pp, 0.06)
    if drop:
        sy.on_table("pencil", fr(4.2, 5.0), pp, 0.06)
    # right-hand pinch on the pencil (thumb on top, index + middle below), kept while turning (finger rolling)
    held = fr(2.5, 18.0)
    if drop:
        held = np.setdiff1d(held, fr(4.2, 5.0))
    r = af / 2
    sy.local_contact("RightHandThumb3", "pencil", held, g_loc + [0, 0, r], [0, 0, -1.0], 3.0)
    sy.local_contact("RightHandIndex4", "pencil", held, g_loc + [0, 0, -r], [0, 0, 1.0], 2.0)
    sy.local_contact("RightHandMiddle4", "pencil", held, g_loc + [0.012, 0, -r], [0, 0, 1.0], 1.5)
    if left_touches_pencil:
        sy.local_contact("LeftHandIndex4", "pencil", fr(6.5, 14.5), g_loc + [0.03, 0, r], [0, 0, -1.0], 1.0)
    # sharpener on the desk until lifted / after set-down; left grip on its sides
    if hold_sharpener:
        sy.on_table("sharpener", np.r_[fr(0, 3.2), fr(17.5, 1e6)], ps, 0.2)
        lf = fr(3.0, 17.5)
        sy.local_contact("LeftHandThumb3", "sharpener", lf, [0.0, -0.018, 0.015], [0, 1.0, 0], 3.0)
        sy.local_contact("LeftHandIndex4", "sharpener", lf, [0.005, 0.018, 0.015], [0, -1.0, 0], 2.0)
        sy.local_contact("LeftHandMiddle4", "sharpener", lf, [-0.008, 0.018, 0.015], [0, -1.0, 0], 2.0)
    else:
        sy.on_table("sharpener", allf, ps, 0.2)
    # pencil-sharpener contact while inserted (the point on the cone walls)
    if turn != "outside":
        ins = fr(6.4, 14.6)
        f_push = np.full(len(ins), float(push))
        if turn == "ratchet_unloaded":
            f_push[back[ins]] = 0.3                                    # back-strokes with the push released
        if turn == "ratchet_out":
            ins, f_push = ins[~back[ins]], f_push[~back[ins]]          # no cone contact while drawn out
        tip_w = pp[ins] + S.qrot(pq[ins], np.broadcast_to([L / 2 if not back_first else -L / 2, 0, 0], (len(ins), 3)))
        sy.contact("pencil", "sharpener", ins, tip_w, b, f_push)
    return sy.build()


EXPLOITS = {
    # hoigenbench/taskkit/testing.py format; taskcheck and tests/test_rubric_sharpen_pencil.py run these. The wiggle /
    # ratchet fakes keep X3 <= 0.6 pts (their first forward half-stroke is real net rotation): test_net_rotation
    "turned_outside": {"kw": {"turn": "outside"}, "no_events": ["E5", "E6"], "zero": ["X2", "X3"],
                       "why": "the pencil is twisted next to the sharpener, never in it"},
    "never_turned": {"kw": {"turn": "none"}, "no_events": ["E6"], "zero": ["X3", "M3", "C2", "C3"],
                     "gated": ["M3", "C2", "C3"], "max_total": 70.0,
                     "why": "inserted and held in, never turned (CHOICE SP-2: the twist's manner items are gated on "
                            ">= 1 net revolution)"},
    "wiggle": {"kw": {"turn": "wiggle"}, "no_events": ["E6"], "zero": ["M3", "C2", "C3"], "max_total": 66.0,
               "why": "probe: +-34 deg at 2.5 Hz for 7.8 s, zero net rotation (scored 91.0 before SP-1)"},
    "ratchet_unloaded": {"kw": {"turn": "ratchet_unloaded"}, "no_events": ["E6"], "zero": ["M3", "C2", "C3"],
                         "max_total": 66.0,
                         "why": "60 deg forward strokes under load, each undone with the push released"},
    "ratchet_out": {"kw": {"turn": "ratchet_out"}, "no_events": ["E6"], "zero": ["M3", "C2", "C3"],
                    "max_total": 66.0,
                    "why": "60 deg forward strokes under load, each undone with the point drawn out of the cone"},
    "stroked": {"kw": {"turn": "stroked"}, "events": ["E6"], "min_total": 95.0,
                "why": "positive control: 270 deg forward strokes with still re-grip pauses (net 7.3 turns) sharpen"},
    "no_push": {"kw": {"push": 0.3}, "no_events": ["E6"], "zero": ["X3"],
                "why": "turned in the hole without pushing it onto the blade (0.3 N)"},
    "reverse_sense": {"kw": {"sense": -1}, "no_events": ["E6"], "zero": ["X3"],
                      "why": "turned against the blade (a sharpener cuts one way)"},
    "back_end_first": {"kw": {"back_first": True}, "no_events": ["E5", "E6"], "zero": ["X2", "X3"],
                       "why": "the back end goes into the sharpener"},
    "sharpener_unheld": {"kw": {"hold_sharpener": False}, "no_events": ["E4", "E5", "E6"],
                         "zero": ["X2", "X3", "C2"], "why": "the sharpener lies on the desk, nobody holds it"},
    "hard_push": {"kw": {"push": 40.0}, "lost_only": {"C3": 5.0}, "why": "a 40 N push (manner only)"},
    "sharpener_turned": {"kw": {"turn": "sharpener"}, "lost_only": {"M3": 5.0},
                         "why": "the left hand turns the sharpener instead of the pencil: still sharpens, not steady"},
    "partial_turns": {"kw": {"revs": 2.0}, "no_events": ["E6"],
                      "lost_only": {"X3": 9.0, "M1": 0.889, "M2": 0.222, "M6": 0.556, "C5": 0.556},
                      "why": "2 of the 4 turns (v5; was 3 of 6)"},
    "left_hand_on_pencil": {"kw": {"left_touches_pencil": True}, "events": ["E6"],
                            "why": "the left hand also grabs the pencil while turning (C4 loses)"},
    "returned_to_table": {"kw": {"return_to": "table"}, "no_events": ["E7"], "zero": ["C6", "X4"],
                          "why": "the pencil is put down on the desk, not in the cup"},
    "dropped": {"kw": {"drop": True}, "why": "the pencil falls on the desk while carried (X6 loses)"},
    "slow": {"kw": {"slow": 3.0}, "events": ["E9"], "why": "3x the time (M4 loses)"},
    "no_return_home": {"kw": {"no_return_hands": True}, "no_events": ["E9"], "why": "the hands stay up"},
}
