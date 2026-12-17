"""cabinet_knob fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log() is
the scripted ideal: one hand (`side`, default R) pulls the drawer out, takes the screwdriver by its handle; the other
hand pulls the cabinet door open by its knob and keeps holding the knob from the front while the screwdriver's blade
goes into the screw's slot inside the door and turns it 1.5 turns in (the screw advancing on its helix); the tool goes
back in the drawer, the other hand pushes the door shut, the tool hand pushes the drawer shut, both hands go home.
Keyword switches make the exploits."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
CAB, DOOR, KNOB, SCREW, DRIVER, DRAWER = "cab", "cab_door", "cab_knob", "cab_knob_screw", "driver", "drawer"


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def ride(fl, obj, base, t0, t1=None):
    """obj keeps its pose relative to base over [t0, t1] (sippy_cup's helper)."""
    i, j = fl.oi(obj), fl.oi(base)
    f0 = fl.f(t0)
    fr = fl.fr(t0, t1)
    rp = S.qinvrot(fl.obj_quat[f0, j], fl.obj_pos[f0, i] - fl.obj_pos[f0, j])
    rq = S.qmul(S.qconj(fl.obj_quat[f0, j]), fl.obj_quat[f0, i])
    fl.obj_pos[fr, i] = fl.obj_pos[fr, j] + S.qrot(fl.obj_quat[fr, j], np.broadcast_to(rp, (len(fr), 3)))
    fl.obj_quat[fr, i] = S.qmul(fl.obj_quat[fr, j], np.broadcast_to(rq, (len(fr), 4)))


def success_log(*, side: str = "R", turn: str = "tool", tool_held: bool = True, knob_hand: bool = True,
                door_deg: float = 90.0, close_door: bool = True, door_by_body: bool = True, close_drawer: bool = True,
                tamper: bool = False, push_tool: float = 0.0, drop_tool: bool = False, release_high: float = 0.0, release_dx: float = 0.0, slow: float = 1.0,
                home: bool = True, duration_s: float = 40.0):
    """turn: "tool" (the screwdriver turns the screw) | "fingers" (the tool hand's fingers turn the head, the tool
    parked) | "tap" (fingers turn it, the tool touches the screw only in the last 0.8 s) | "wiggle" (+-30 deg rocking,
    no net turn) | "none"."""
    k = float(slow)
    o = "L" if side == "R" else "R"
    fl = F.FakeLog(rest(), max(duration_s, 24.0 * k + 4.0))
    T = lambda v: v * k
    C = fl.obj_const(CAB)
    th = C["thread"]
    kp = float(th["pitch"]) / (2 * np.pi)
    seat_z, phi0 = float(th["seat_pos"][2]), float(th["phi0"])
    Hs, Ho = F.SOMA.hand(side), F.SOMA.hand(o)
    # ---- drawer: `side` pulls it out 0.18 m
    lay_d = fl.reach(side, DRAWER, T(0.5), T(1.5), style="handle")
    fl.grasp(side, DRAWER, T(1.5), T(3.0), lay_d, force=3.0)
    fl.actuate(DRAWER, [(T(1.7), 0.0), (T(2.8), 0.18)])
    ax_d = np.asarray(fl.obj_const(DRAWER)["joint"]["axis_world"], float)
    pdr0, qdr0 = fl.obj_pose(DRIVER, 0)
    fr_open = fl.fr(T(1.7))
    q_dr = fl.extra[f"{DRAWER}_q"]
    i_dr = fl.oi(DRIVER)
    fl.obj_pos[fr_open, i_dr] = pdr0 + q_dr[fr_open, None] * ax_d[None, :]     # the screwdriver rides in the drawer box
    if push_tool:
        fl.move(DRIVER, [(T(3.4), None, None), (T(3.9), fl.obj_pose(DRIVER, T(3.4))[0] + [-push_tool, 0, 0], None)],
                slide=True)
        fl.touch(Hs.fingers["index"][-1], DRIVER, T(3.4), T(3.9), [0.0, 0.0, -0.16], [-1.0, 0, 0], force=2.0)
    # ---- the screwdriver: `side` wraps its handle
    lay_t = fl.reach(side, DRIVER, T(3.0), T(4.0), style="handle", height=-0.16)
    t_put = T(14.0)
    fl.grasp(side, DRIVER, T(4.0), T(12.4) if release_high else (t_put if not drop_tool else T(13.0)), lay_t, force=4.0)   # v8: release_high lets go in the air
    # ---- the door: the other hand pulls it open by the knob
    pk0, qk0 = fl.obj_pose(KNOB, 0)
    lay_k = fl.reach(o, KNOB, T(3.0), T(4.0), style="pinch", height=-0.016)
    t_kr = T(12.0)
    fl.grasp(o, KNOB, T(4.0), t_kr if knob_hand else T(6.5), lay_k, force=3.0)
    _, qd0 = fl.obj_pose(DOOR, 0)
    q_door = np.zeros(fl.T)

    def door_track(t0, t1, a0, a1):
        fr = fl.fr(t0, t1)
        u = F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9))
        q_door[fr] = a0 + u * (a1 - a0)
        q_door[fl.fr(t1)] = a1

    door_track(T(4.3), T(5.8), 0.0, door_deg * DEG)
    if close_door:
        door_track(T(12.6), T(13.8), door_deg * DEG, 0.0)
    i_d = fl.oi(DOOR)
    for f_ in range(fl.T):
        fl.obj_quat[f_, i_d] = S.qmul(qd0, qz(-q_door[f_]))                  # hinge axis = door -z
    fl.set_extra(f"{DOOR}_q", q_door)
    ride(fl, KNOB, DOOR, 0.0)
    # ---- the screw: phi from the turning, its pose on the knob's helix
    phi = np.full(fl.T, phi0)
    t_a, t_b = T(8.2), T(11.2)
    fr = fl.fr(t_a, t_b)
    u = F.minjerk((fl.t[fr] - t_a) / (t_b - t_a))
    phi_end = 25.0 * DEG
    if turn in ("tool", "fingers", "tap"):
        phi[fr] = phi0 + u * (phi_end - phi0)
        phi[fl.fr(t_b)] = phi_end
    elif turn == "wiggle":
        phi[fr] = phi0 + 30 * DEG * np.sin(2 * np.pi * 2.5 * (fl.t[fr] - t_a))
    pk, qk = fl.obj_pose(KNOB)
    i_s = fl.oi(SCREW)
    _, qs0 = fl.obj_pose(SCREW, 0)
    q_rel0 = S.qmul(S.qconj(qk[0]), qs0)                                        # = qz(phi0) up to the twist origin
    for f_ in range(fl.T):
        fl.obj_pos[f_, i_s] = pk[f_] + S.qrot(qk[f_], np.array([0.0, 0.0, seat_z + kp * phi[f_]]))
        fl.obj_quat[f_, i_s] = S.qmul(qk[f_], S.qmul(qz(phi[f_] - phi0), q_rel0))
    fl.set_extra(f"{KNOB}_thread_engaged", np.ones(fl.T))
    fl.set_extra(f"{KNOB}_thread_angle", phi if not tamper else np.where(fl.t >= t_a, phi_end, phi0))
    fl.set_extra(f"{KNOB}_thread_part", np.zeros(fl.T))
    if tamper:                                                                   # the poses never turn (the tool idles)
        for f_ in range(fl.T):
            fl.obj_pos[f_, i_s] = pk[f_] + S.qrot(qk[f_], np.array([0.0, 0.0, seat_z + kp * phi0]))
            fl.obj_quat[f_, i_s] = S.qmul(qk[f_], q_rel0)
    # ---- the screwdriver: lifted, carried to the screw, blade in the slot turning with it, back into the drawer
    hb = float(fl.obj_const(SCREW)["head_height"])
    q_flip = np.array([0.0, 1.0, 0.0, 0.0])                                      # driver z = -screw z, x = slot x
    ps, qs = fl.obj_pose(SCREW)
    p_in = lambda f_: ps[f_] + S.qrot(qs[f_], np.array([0.0, 0.0, hb - 0.0004]))
    f7 = fl.f(T(7.6))
    p_app = p_in(f7) + S.qrot(qs[f7], np.array([0.0, 0.0, 0.03]))
    p_lift = fl.obj_pose(DRIVER, T(4.2))[0] + np.array([0.0, 0.0, 0.08])
    fl.move(DRIVER, [(T(4.2), None, None), (T(4.8), p_lift, None), (T(6.8), p_app, S.qmul(qs[f7], q_flip)),
                     (T(7.6), p_in(f7), S.qmul(qs[f7], q_flip))], support_after=None)
    park = p_app + np.array([0.06, -0.04, 0.0])
    t_off = T(11.6)
    if turn == "tool" or turn == "wiggle":
        for f_ in range(fl.f(T(7.6)), fl.f(t_off) + 1):
            fl.obj_pos[f_, i_dr] = p_in(f_)
            fl.obj_quat[f_, i_dr] = S.qmul(qs[f_], q_flip)
        fl.contact(DRIVER, SCREW, fl.fr(T(7.6), t_off), np.array([p_in(f_) for f_ in fl.fr(T(7.6), t_off)]),
                   np.broadcast_to(S.qrot(qs[f7], [0.0, 0.0, -1.0]), (len(fl.fr(T(7.6), t_off)), 3)), 4.0)
    else:
        fl.move(DRIVER, [(T(7.6), None, None), (T(8.0), park, None)], support_after=None)
        fl.touch(Hs.fingers["thumb"][-1], SCREW, t_a, t_b, [0.0, 0.004, 0.002], [0.0, -1.0, 0.0], force=3.0)
        fl.touch(Hs.fingers["index"][-1], SCREW, t_a, t_b, [0.0, -0.004, 0.002], [0.0, 1.0, 0.0], force=3.0)
        if turn == "tap":
            fl.move(DRIVER, [(t_b - T(0.8), None, None), (t_b - T(0.6), p_in(fl.f(t_b)), None)], support_after=None)
            n = fl.fr(t_b - T(0.6), t_b + T(0.3))
            fl.contact(DRIVER, SCREW, n, np.array([p_in(f_) for f_ in n]),
                       np.broadcast_to(S.qrot(qs[f7], [0.0, 0.0, -1.0]), (len(n), 3)), 4.0)
            for f_ in n:
                fl.obj_pos[f_, i_dr] = p_in(f_)
    if not tool_held:                                   # the tool hand lets go of the handle while the screw turns
        fl._holds = [h for h in fl._holds if not (h["obj"] == DRIVER)]
        fl.grasp(side, DRIVER, T(4.0), T(7.6), lay_t, force=4.0)
        fl.home(side, T(7.8), T(8.6))
    # put back in the drawer (still open 0.18 m) or dropped on the floor
    p_back = pdr0 + 0.18 * ax_d
    if drop_tool:
        fl.move(DRIVER, [(t_off, None, None), (T(12.4), p_in(fl.f(t_off)) + np.array([0.15, -0.10, -0.05]), None),
                         (T(13.2), np.array([0.0, -0.05, 0.02]), qdr0)], support_after="")
    elif release_high:   # v8: let go release_high above the drawer floor (and release_dx sideways: tossed); it falls in
        p_land = p_back + np.array([release_dx, 0.0, 0.0])
        fl.move(DRIVER, [(t_off, None, None), (T(12.4), p_back + np.array([0.0, 0.0, release_high]), qdr0),
                         (T(12.4) + np.sqrt(2 * release_high / 9.81), p_land, qdr0)], support_after="")
        fl.contact(DRIVER, DRAWER, fl.fr(T(13.6)), np.broadcast_to(p_land, (len(fl.fr(T(13.6))), 3)),
                   np.broadcast_to([0, 0, -1.0], (len(fl.fr(T(13.6))), 3)), 0.7)
    else:
        fl.move(DRIVER, [(t_off, None, None), (T(12.4), p_back + np.array([0.0, 0.0, 0.10]), qdr0),
                         (T(13.6), p_back, qdr0)], support_after="")
        fl.contact(DRIVER, DRAWER, fl.fr(T(13.6)), np.broadcast_to(p_back, (len(fl.fr(T(13.6))), 3)),
                   np.broadcast_to([0, 0, -1.0], (len(fl.fr(T(13.6))), 3)), 0.7)
    # ---- the door pushed shut by the other hand's palm
    if close_door and door_by_body:
        fl.touch(Ho.palm, DOOR, T(12.5), T(13.9), [0.20, -0.02, 0.15], [0, 1.0, 0], force=4.0, ent=CAB)
    # ---- the drawer pushed shut by the tool hand
    if close_drawer:
        lay_d2 = fl.reach(side, DRAWER, T(14.0), T(14.8), style="handle")
        fl.grasp(side, DRAWER, T(14.8), T(16.2), lay_d2, force=3.0)
        fl.actuate(DRAWER, [(T(15.0), 0.18), (T(16.0), 0.0)])
        fr2 = fl.fr(T(15.0))
        if not drop_tool:
            fl.obj_pos[fr2, i_dr] = pdr0 + fl.extra[f"{DRAWER}_q"][fr2, None] * ax_d[None, :]
    if home:
        fl.home(o, T(14.2), T(15.6))
        fl.home(side, T(16.4), T(18.0))
    return fl.build()


EXPLOITS = {
    "other_hand": {"kw": {"side": "L"}, "why": "the left hand opens the drawer and drives the screw, the right holds the "
                   "knob and shuts the door (either hand per role, AUTHORING 14.1)", "events": ["E1", "E2", "E3", "E4",
                   "E5", "E6"], "min_total": 85},
    "fingers_turn": {"kw": {"turn": "fingers"}, "why": "the screw turned by the fingers, the screwdriver parked nearby",
                     "no_events": ["E4"], "zero": ["X4"]},
    "tool_taps_at_end": {"kw": {"turn": "tap"}, "why": "fingers turn the screw; the blade touches it only in the last "
                         "0.8 s (holes 1 / 16)", "no_events": ["E4"], "zero": ["X4"]},
    "tool_not_held": {"kw": {"tool_held": False}, "why": "the blade sits in the slot and the screw turns with no hand on "
                      "the screwdriver", "no_events": ["E4"], "zero": ["X4"]},
    "wiggle": {"kw": {"turn": "wiggle"}, "why": "the screw rocked +-30 deg at 2.5 Hz with no net turn (hole 3)",
               "no_events": ["E4"], "zero": ["X4"]},
    "no_turn": {"kw": {"turn": "none"}, "why": "the screw never turned", "no_events": ["E4"], "zero": ["X4", "X5", "X7"]},
    "tampered_thread": {"kw": {"tamper": True}, "why": "extra/<knob>_thread_angle says tight, the poses never turned",
                        "no_events": ["E4"], "zero": ["X4"]},
    "knob_not_held": {"kw": {"knob_hand": False}, "why": "the other hand lets go of the knob before the screw turns",
                      "lost_only": ["C1"]},
    "door_ajar": {"kw": {"door_deg": 30.0}, "why": "the door opened only 30 deg", "no_events": ["E3", "E4"],
                  "zero": ["X3", "X4"]},
    "door_left_open": {"kw": {"close_door": False}, "why": "the cabinet left open", "no_events": ["E5"],
                       "zero": ["X5", "M5"]},
    "door_shuts_itself": {"kw": {"door_by_body": False}, "why": "the door swings shut with no body contact (hole 7)",
                          "no_events": ["E5"], "zero": ["X5"]},
    "drawer_left_open": {"kw": {"close_drawer": False}, "why": "the drawer left open", "no_events": ["E6"],
                         "zero": ["X6"]},
    "tool_pushed": {"kw": {"push_tool": 0.05}, "why": "the screwdriver pushed 5 cm along the drawer before the grasp",
                    "lost_only": ["C4"]},
    "tool_dropped": {"kw": {"drop_tool": True}, "why": "the screwdriver dropped to the floor after tightening (hole 17)",
                     "lost_includes": ["M7"]},
    "tool_released_high": {"kw": {"release_high": 0.07}, "why": "v8: the hand lets go of the screwdriver 7 cm above the "
                           "drawer floor; it falls in", "lost_includes": ["M7"]},
    "tool_tossed": {"kw": {"release_high": 0.03, "release_dx": 0.10}, "why": "v8: the screwdriver let go 3 cm up and "
                    "tossed 10 cm sideways into the drawer", "lost_includes": ["M7"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 120.0}, "why": "the same performance 3x slower", "lost_includes": ["M3"]},
    "no_return": {"kw": {"home": False}, "why": "both hands stay where they stopped", "no_events": ["E7"]},
}
