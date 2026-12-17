"""door_locks fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log() is
the scripted ideal: one hand (`side`, default R) pinches the thumb turn and turns it a quarter turn (the bolt follows
the cam), lets go, pinches the hanging chain knob, carries it to 25 mm in front of the track's entry window with its
head toward the door, pushes it in, slides it to the closed end, lets go and goes home. Keyword switches make the
exploits."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
DOOR, TURN, KNOB, TRACK, CHAIN = "door", "door_turn", "chain_knob", "door_track", "door_chain"


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 25.0):
    return F.null_log(rest(), duration_s)


def qaxis(ax, a):
    ax = np.asarray(ax, float)
    return np.r_[np.cos(a / 2), np.sin(a / 2) * ax / np.linalg.norm(ax)]


def mat2q(R):
    return S.mat2q(np.asarray(R, float))


def success_log(*, side: str = "R", turn_deg: float = 90.0, turn_mode: str = "pinch", turn_by_body: bool = True,
                tamper_bolt: bool = False, wiggle: bool = False, chain_first: bool = False, knob: str = "ok",
                knob_grip: str = "knob", slide_mode: str = "pinch", knob_by_body: bool = True, let_go: bool = True,
                falls_out: bool = False, tap: bool = False, turn_force: float = 3.0, idle_on_door: bool = False,
                drape: bool = False, unlock: bool = False, slow: float = 1.0, home: bool = True, duration_s: float = 25.0):
    """knob: "ok" | "teleport" (behind the lips mid-slot, never through the window) | "front" (held in front of the
    closed end, not in) | "window" (in, never slid) | "none" | "pinch_only" (pinched 0.3 s where it
    hangs, never moved). knob_grip: "knob" | "chain" (the last link pinched).
    slide_mode: "pinch" | "finger" (let go after the entry, a fingertip pushes it along). turn_mode: "pinch" | "palm"."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 14.0 * k + 4.0))
    T = lambda v: v * k
    Hs = F.SOMA.hand(side)
    dc = fl.obj_const(DOOR)
    tc = dc["track"]
    ax = np.asarray(dc["turn"]["axis_world"], float)
    kb = float(dc["bolt"]["k_m_per_rad"])
    # ---- timing: deadbolt block then chain block (or the reverse)
    tA, tB = (T(0.5), T(4.0)) if not chain_first else (T(6.0), T(0.5))
    def deadbolt():
        # ---- the thumb turn
        i_t = fl.oi(TURN)
        _, qt0 = fl.obj_pose(TURN, 0)
        q = np.zeros(fl.T)
        if turn_mode == "pinch":
            lay = fl.reach(side, TURN, tA, tA + T(1.0), style="pinch")
            fl.grasp(side, TURN, tA + T(1.0), tA + T(2.6), lay, force=turn_force)
        else:                                   # an open palm / fingertips pushing the tab's side (no opposition)
            lay = fl.reach(side, TURN, tA, tA + T(1.0), style="pinch")
            fl.touch(Hs.palm, TURN, tA + T(1.0), tA + T(2.6), [-0.006, -0.013, 0.012], [1.0, 0, 0], force=4.0)
            fl.touch(Hs.fingers["index"][-1], TURN, tA + T(1.0), tA + T(2.6), [-0.006, -0.013, 0.015], [1.0, 0, 0],
                     force=2.0)
        a0, a1 = tA + T(1.2), tA + T(2.2)
        fr = fl.fr(a0, a1)
        u = F.minjerk((fl.t[fr] - a0) / (a1 - a0))
        if wiggle:
            q[fr] = 45 * DEG + 30 * DEG * np.sin(2 * np.pi * 2.5 * (fl.t[fr] - a0))
            q[fl.fr(a1)] = 45 * DEG
            q[fr] = np.clip(q[fr], 0, None)
        else:
            q[fr] = u * turn_deg * DEG
            q[fl.fr(a1)] = turn_deg * DEG
        if not turn_by_body:                    # the turn rotates on its own while the hand is elsewhere
            fl._holds = [h for h in fl._holds if h["obj"] != TURN]
            sh = T(12.0)
            q = np.zeros(fl.T)
            fr = fl.fr(sh, sh + T(1.0))
            q[fr] = F.minjerk((fl.t[fr] - sh) / T(1.0)) * turn_deg * DEG
            q[fl.fr(sh + T(1.0))] = turn_deg * DEG
        if unlock:                          # turned back to unlocked later by the palm
            u0, u1 = T(13.0), T(13.8)
            fr2 = fl.fr(u0, u1)
            q[fr2] = (1 - F.minjerk((fl.t[fr2] - u0) / (u1 - u0))) * turn_deg * DEG
            q[fl.fr(u1)] = 0.0
            fl.touch(Hs.palm, TURN, u0 - T(0.2), u1, [0.006, -0.013, 0.0], [-1.0, 0, 0], force=3.0)
        if not tamper_bolt:
            for f_ in range(fl.T):
                fl.obj_quat[f_, i_t] = S.qmul(qaxis(ax, q[f_]), qt0)
            fl.set_extra(f"{DOOR}_turn_q", q)
            fl.set_extra(f"{DOOR}_bolt_q", kb * q)
        else:                                   # the log says thrown, the turn's pose never moved
            fl.set_extra(f"{DOOR}_turn_q", q)
            fl.set_extra(f"{DOOR}_bolt_q", kb * q)
        if turn_mode == "pinch" and not chain_first:
            pass

    def chain():
        # ---- the chain knob
        org = np.asarray(tc["origin_world"], float)
        sa, da, ua = (np.asarray(tc[k_], float) for k_ in ("s_axis_world", "depth_axis_world", "up_axis_world"))
        P = lambda s, d, z=0.0: org + s * sa + d * da + z * ua
        Rk = np.column_stack([sa, np.cross(da, sa), da])            # knob z toward the person, x along the slot
        qk = mat2q(Rk)
        d_mid = 0.5 * (tc["channel_d"][0] + tc["channel_d"][1])
        s_win = 0.5 * (tc["window_s"][0] + tc["window_s"][1])
        s_end = float(tc["head_r"]) + 0.0003
        t0 = tB
        i_k = fl.oi(KNOB)
        pk0, qk00 = fl.obj_pose(KNOB, 0)
        if knob == "pinch_only":
            lay_k = fl.reach(side, KNOB, t0 + T(0.2), t0 + T(1.2), style="pinch")
            fl.grasp(side, KNOB, t0 + T(1.2), t0 + T(1.5), lay_k, force=2.0)
            return
        if knob != "none":
            style = "pinch"
            lay_k = fl.reach(side, KNOB, t0 + T(0.2), t0 + T(1.2), style=style)
            t_open = t0 + T(5.0) if let_go else fl.t[-1] + 1.0
            if slide_mode == "finger":
                t_open_1 = t0 + T(3.0)
            else:
                t_open_1 = t_open
            if knob_by_body:
                if knob_grip == "knob":
                    fl.grasp(side, KNOB, t0 + T(1.2), t_open_1, lay_k, force=2.0)
                else:                           # pinch the last chain link just above the knob (entity door_chain)
                    fl.grasp(side, KNOB, t0 + T(1.2), t_open_1, lay_k, force=2.0, links=[])
                    th, ix = Hs.fingers["thumb"][-1], Hs.fingers["index"][-1]
                    kl = float(dc["chain"]["knob_len_m"])
                    fl.touch(th, KNOB, t0 + T(1.2), t_open_1, [0.002, 0.0, kl + 0.004], [-1.0, 0, 0], force=2.0, ent=CHAIN)
                    fl.touch(ix, KNOB, t0 + T(1.2), t_open_1, [-0.002, 0.0, kl + 0.004], [1.0, 0, 0], force=2.0, ent=CHAIN)
            keys = [(t0 + T(1.4), None, None), (t0 + T(2.4), P(s_win, 0.025), qk)]
            if knob == "ok":
                keys += [(t0 + T(2.9), P(s_win, d_mid), qk), (t0 + T(3.9), P(s_end, d_mid), qk)]
            elif knob == "teleport":
                keys = [(t0 + T(1.4), None, None), (t0 + T(2.4), P(0.03, 0.025), qk), (t0 + T(2.9), P(0.03, d_mid), qk),
                        (t0 + T(3.9), P(s_end, d_mid), qk)]
            elif knob == "front":
                keys += [(t0 + T(2.9), P(s_win, 0.015), qk), (t0 + T(3.9), P(s_end, 0.015), qk)]
            elif knob == "window":
                keys += [(t0 + T(2.9), P(s_win, d_mid), qk)]
            fl.move(KNOB, keys, support_after=None)
            if slide_mode == "finger":          # after the entry the fingertip pushes the collar along the slot
                fl.touch(Hs.fingers["index"][-1], KNOB, t0 + T(3.0), t0 + T(4.4), [0.0045, 0.0, 0.012], [-1.0, 0, 0],
                         force=1.5)
            if not knob_by_body:                # nobody touches it: the hand stays away
                pass
            if falls_out:                        # seated, let go, then it slides back out and hangs again
                fl.move(KNOB, [(t0 + T(6.2), None, None), (t0 + T(6.6), P(s_win, d_mid), qk), (t0 + T(7.0), P(s_win, 0.03), qk),
                               (t0 + T(7.6), pk0, qk00)], support_after=None)
            if tap:
                fl.touch(Hs.fingers["index"][-1], KNOB, t0 + T(6.4), t0 + T(6.5), [0.0, 0.0, 0.012], [0, 0, -1.0], force=1.0)

    if chain_first:
        chain()
        deadbolt()
    else:
        deadbolt()
        chain()
    if idle_on_door:
        o = "L" if side == "R" else "R"
        fl.touch(F.SOMA.hand(o).palm, DOOR, T(0.5), T(9.0), [0.10, 0.0, 1.20], [0, 1.0, 0], force=5.0)
    if drape:
        fl.touch("R_Forearm" if "R_Forearm" in fl.links else F.SOMA.hand(side).palm, KNOB, tB + T(1.0), tB + T(4.0),
                 [0.0, 0.0, 0.03], [0, 0, -1.0], force=1.0, ent=CHAIN)
    if home:
        t_end = tB + T(5.4) if not chain_first else tA + T(3.0)
        fl.home(side, t_end, t_end + T(1.4))
    return fl.build()


EXPLOITS = {
    "other_hand": {"kw": {"side": "L"}, "why": "the left hand does both locks (either hand, AUTHORING 14.1)",
                   "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95},
    "chain_first": {"kw": {"chain_first": True}, "why": "the chain first, then the deadbolt (ambiguity 5)",
                    "events": ["E2", "E5"], "lost_only": ["M1"]},
    "turn_by_nobody": {"kw": {"turn_by_body": False}, "why": "the thumb turn rotates with no hand on it (hole 7)",
                       "no_events": ["E2"], "zero": ["X1"]},
    "tampered_bolt": {"kw": {"tamper_bolt": True}, "why": "extra/door_bolt_q and turn_q say locked, the turn's pose "
                      "never moved", "no_events": ["E2"], "zero": ["X1"]},
    "turned_60": {"kw": {"turn_deg": 60.0}, "why": "the thumb turn turned only 60 deg of 90", "no_events": ["E2"],
                  "zero": ["X1"]},
    "turn_wiggle": {"kw": {"wiggle": True}, "why": "the turn rocked +-30 deg about 45 deg (hole 3)", "no_events": ["E2"],
                    "zero": ["X1"]},
    "turn_palm_push": {"kw": {"turn_mode": "palm"}, "why": "the tab pushed round with the palm / fingertip, no pinch "
                       "(hole 5: the outcome stands, manner C1 only)", "events": ["E2"], "lost_only": ["C1"]},
    "knob_teleport": {"kw": {"knob": "teleport"}, "why": "the knob appears behind the lips mid-slot without passing the "
                      "entry window (a tampered log)", "no_events": ["E4", "E5"], "zero": ["X3", "X4"]},
    "knob_in_front": {"kw": {"knob": "front"}, "why": "the knob held in front of the track at its closed end, never in",
                      "no_events": ["E4", "E5"], "zero": ["X3", "X4"]},
    "knob_left_at_window": {"kw": {"knob": "window"}, "why": "the knob put in but never slid to the end",
                            "events": ["E4"], "no_events": ["E5"], "zero": ["X4", "X5"]},
    "knob_never_let_go": {"kw": {"let_go": False}, "why": "the hand keeps holding the seated knob (hole 9)",
                          "no_events": ["E6"], "zero": ["X5", "M6"]},
    "knob_falls_out": {"kw": {"falls_out": True}, "why": "seated, let go, then the knob slides back out and hangs",
                       "zero": ["X5"]},
    "knob_moves_alone": {"kw": {"knob_by_body": False}, "why": "the knob travels into the track with no body contact "
                         "(hole 7)", "no_events": ["E3", "E4", "E5"], "zero": ["X3", "X4"]},
    "chain_link_pinched": {"kw": {"knob_grip": "chain"}, "why": "the last chain link pinched instead of the knob "
                           "(ambiguity 6)", "events": ["E3", "E4", "E5", "E6"], "min_total": 95},
    "finger_push_slide": {"kw": {"slide_mode": "finger"}, "why": "pinched in, then pushed along the slot by a fingertip "
                          "(the ADL's 'push it')", "events": ["E4", "E5", "E6"], "min_total": 95},
    "tap_after_release": {"kw": {"tap": True}, "why": "a 0.1 s fingertip tap on the seated knob after letting go "
                          "(hole 4)", "events": ["E6"], "min_total": 95},
    "idle_hand_on_door": {"kw": {"idle_on_door": True}, "why": "the idle hand steadies on the door (allowed)",
                          "min_total": 95},
    "chain_drapes": {"kw": {"drape": True}, "why": "the hanging chain touches the working hand / forearm (hole 11)",
                     "min_total": 95},
    "squeezed_turn": {"kw": {"turn_force": 30.0}, "why": "the tab squeezed with 60 N summed", "lost_only": ["C4"]},
    "unlocked_again": {"kw": {"unlock": True}, "why": "the deadbolt locked, then turned back to unlocked at 13 s",
                       "lost_only": {"X1": 7.5, "X6": 1.25}, "note": {"X1": "unlocked again"}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 75.0}, "why": "the same performance 3x slower", "lost_includes": ["M4"]},
    "no_return": {"kw": {"home": False}, "why": "the hand stays where it let go", "no_events": ["E7"]},
    "firm_turn_pinch": {"kw": {"turn_force": 12.0}, "min_total": 99.5,
                        "why": "the tab pinched with 36 N summed (~1.7x the 20.8 N turning need): a "
                               "normal grip margin (C4 2.33 / 5 before the change)"},
    "deadbolt_only": {"kw": {"knob": "none"}, "no_events": ["E3", "E4", "E5"], "note": {"X6": "2/4"},
                      "why": "the chain never touched: X6 pays only the deadbolt's two quarters "
                             "(3.75 / 5 before the change)"},
    "chain_only": {"kw": {"turn_deg": 0.0}, "no_events": ["E2"], "note": {"X6": "2/4"},
                   "why": "the thumb turn touched, never turned: X6 pays only the chain's two quarters "
                          "(3.75 / 5 before the change)"},
    "knob_pinched_only": {"kw": {"knob": "pinch_only"}, "events": ["E3"], "zero": ["X2"],
                          "why": "the hanging knob pinched 0.3 s and left (hole 1: X2 4 / 4 before "
                                 "the change)"},
}
