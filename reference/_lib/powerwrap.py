"""powerwrap (2026-12-08): tool power grip that holds under load. Opt-in, new module; toolfist.py / rollhold.py are not edited.

Why (measured): ToolFist seats the handle on the OPEN palm, so on a thin handle only the pad tips and one end of
the palm touch (and its seat ignores the knuckle links: the handle is planned 3-8 mm inside them), and SeatSqueeze stops on the SUMMED force, so the index / little (the digits with the longest lever against a pitch moment)
stay at 0 N. Here: (1) plan(): the handle is seated in the MCP crease (palm + flexed proximal phalanges), the fingers closed around it, the
thumb pad laid on the handle (natural range, `thumb_margin` deg off every stop); (2) WrapServo: a per-digit force servo (each digit ramps
past contact until ITS OWN force reaches its floor, eases off above its ceiling) that stays on the hand lane for the whole hold, so a digit
that unloads under a tool load is re-tightened.

    tf = TF.ToolFist(ctx, "R", obj, handle_geom, tip=..., palm=...)      # or rollhold.BoxFist for a box handle
    g = PW.plan(tf, gamma=20, mcp_deg=70)                                # g.X, g.q_fist, g.q_open, g.dirs, g.rep, g.thumb_mode, g.margins
    steps = PW.pick_steps("R", obj, lambda c: (g, tf.wrist_for(g.X, p_tool, R_tool)), key="pw", allow=("stand*",))
    # then SP.Move(..., held=obj) gated on blackboard pw_ready; the servo holds the hand lane until blackboard pw_release

STATUS (bench, right body hand, tool taken from a stand, rig loads): 22 mm round handle 1.8 and 2.7 N m pitch <= 3.6 deg (4 of
4 seeds each); box handle 18 x 12 mm 1.0 N m <= 1.5 deg (3 of 3). NOT validated: left hand, set-down, yaw loads (thumb re-seats 6-7 deg at 1.8 N m),
handles lying < ~65 mm over their support (the closing fingers need the room), forearm-aligned screwdriver holds on handles under ~36 mm.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.reach import commanded, write

from . import toolfist as TF

PALM_PARTS = ("palm", "_pad_thenar", "_pad_hypothenar", "Index1", "Middle1", "Ring1", "Pinky1")
FLOORS = {"index": 25.0, "middle": 25.0, "ring": 20.0, "little": 12.0, "thumb": 20.0}     # N per digit (sum ~100 N + the palm's reaction)


def plan(tf, *, gamma=20.0, station=0.0, pc=(0.060, 0.010), mcp_deg=70.0, thumb_phi=150.0, thumb_s=(0.0, 0.045), thumb_margin=8.0,
         crease=True, pre_along=None, thumb_gap_max=3.0, lock_abd=35.0, open_mcp=15.0, open_curl=0.15, knuckles=True):
    """Crease-seated full wrap of tf's handle. Returns a namespace: X (tool in the wrist frame), q_fist (first contact), q_pre (open hook
    for a straight approach), dirs (WrapServo over-close directions), rep (per-digit joint values and link gaps, mm), thumb (gap mm, phi,
    station mm, clearance mm), margins (thumb joint margins to the nearest stop, deg)."""
    tf.gamma, tf.station = float(gamma), float(station)
    X = tf.X(pc=tuple(pc))
    # ToolFist seats on (palm, thenar, hypothenar) only and leaves the handle 3-8 mm INSIDE the knuckle links (Index1 .. Pinky1);
    # in sim the handle then stops ~8 mm short of the planned seat and every planned finger contact is off. Seat on the knuckles too.
    parts = list(PALM_PARTS) if knuckles else ["palm", "_pad_thenar", "_pad_hypothenar"]
    for _ in range(80):
        tf.place(tf.q_open, X)
        dpl = tf.dist(parts)
        if abs(dpl - 0.001) < 0.0003:
            break
        X = (X[0], X[1] + tf.P * float(np.clip(0.001 - dpl, -0.002, 0.002)))
    q0, gaps, dp = None, {}, None
    if crease:
        X, q0, gaps, dp = tf.seat_crease(X, mcp_deg=mcp_deg, palm_parts=tuple(parts))
    q, rep = tf.close(X, q0=q0, thumb=False)
    th = tf.thumb_to(q, X, phi=thumb_phi, s_rng=thumb_s, margin=thumb_margin)
    s = tf.side
    thumb_mode = "handle"
    if th[0] > thumb_gap_max:                  # the pad cannot reach the handle past the fingers: lock the thumb OVER the fingers instead
        thumb_mode = "lock"
        for j in ("cmc_abd", "cmc_opp", "cmc_flex", "mcp_flex", "ip_flex"):
            q[f"{s}_thumb_{j}"] = tf.q_open.get(f"{s}_thumb_{j}", 0.0)
        hi = {j: tf.rng[f"{s}_thumb_{j}"][1] - thumb_margin for j in ("cmc_opp", "cmc_flex", "mcp_flex", "ip_flex")}
        q, rep_t = tf.close(X, q0=q, fingers=(), thumb=True, thumb_abd=lock_abd, thumb_max=hi)
        rep["thumb"] = rep_t["thumb"]
    marg = {}
    for j in ("cmc_abd", "cmc_opp", "cmc_flex", "mcp_flex", "ip_flex"):
        jn = f"{s}_thumb_{j}"
        v = math.degrees(q.get(jn, 0.0))
        marg[j] = round(min(v - tf.rng[jn][0], tf.rng[jn][1] - v), 1)
    along = tf.F + tf.P if pre_along is None else np.asarray(pre_along, float)
    along = along / np.linalg.norm(along)
    q_pre = tf.pre_shape(X, q, offs=tuple(np.arange(0.0, 0.061, 0.01)), along=along, tol=0.004)
    # q_open: an OPEN hand (slightly flexed fingers, abducted thumb) that is clear of the tool with the palm on the handle: the approach shape
    # for a palm-first landing (a dev run: the hooked q_pre swept the handle off its rest on a blended approach)
    q_op = dict(tf.q_open)
    for f in TF.FINGERS4:
        q_op[f"{s}_{f}_mcp_flex"], q_op[f"{s}_{f}_curl"] = math.radians(open_mcp), open_curl
    tf.place(q_op, X)
    open_gap = min(tf.dist(tf.links(f), "tool") for f in TF.FINGERS4 + ("thumb",))
    dirs = tf.past_dirs(q, X)
    for f in TF.FINGERS4:                      # MCP + curl 1:1 pressed the PROXIMAL phalanx on the handle and left the pad off it;
        dirs[f] = finger_press_dir(tf, q, X, f, prox_touch=rep[f][1][0] < 1.5)    # ramp the joints that bring the pad to the handle axis
    if thumb_mode == "lock":                   # over-close direction of a locked thumb: flex MCP / IP onto the fingers
        dirs["thumb"] = {f"{s}_thumb_mcp_flex": 1.0, f"{s}_thumb_ip_flex": 1.0, f"{s}_thumb_cmc_opp": 0.5}
    tf.k.sync(tf.ctx.obs["mj_qpos"])
    return SimpleNamespace(X=X, q_fist=q, q_pre=q_pre, dirs=dirs, rep=rep, thumb=th, margins=marg, prox_gaps=gaps, palm_gap=dp, along=along, thumb_mode=thumb_mode,
                           q_open=q_op, open_gap_mm=round(open_gap * 1e3, 1), tf_P=np.asarray(tf.P, float).copy())


def finger_press_dir(tf, q, X, f, d=0.05, prox_touch=False, mcp_cap=0.3):
    """{joint: weight in [0, 1]}: how much MCP flexion / curl moves finger f's pad toward the handle axis (numeric, plan time). With the
    proximal phalanx already on the handle the MCP weight is capped at mcp_cap (it would only press the proximal bone on the handle)."""
    s = tf.side
    a0 = tf.hc + tf.station * tf.tip

    def rad(qq):
        W = tf.place(qq, X)
        pad = np.mean([tf.d.geom_xpos[g] for g in tf.geoms[TF.FB[f] + "4_pad"]], axis=0)
        pl = X[0].T @ (W.R.T @ (pad - W.p) - X[1]) - a0
        return float(np.linalg.norm(pl - float(pl @ tf.tip) * tf.tip))

    r0, w = rad(q), {}
    for j in ("mcp_flex", "curl"):
        jn = f"{s}_{f}_{j}"
        w[jn] = max(0.0, (r0 - rad({**q, jn: q.get(jn, 0.0) + d})) / d)
    mx = max(w.values())
    w = {k: (v / mx if mx > 1e-6 else 1.0) for k, v in w.items()}
    if prox_touch:
        w[f"{s}_{f}_mcp_flex"] = min(w[f"{s}_{f}_mcp_flex"], mcp_cap)
    if w[f"{s}_{f}_curl"] < 0.5:
        w[f"{s}_{f}_curl"] = 0.5
    return w


def digit_forces(ctx, side, obj):
    """{digit: N} with the FINGERS counted on their middle + distal phalanges only (links 3, 4: the wrap), the thumb on all its links,
    plus "palm" (everything else of the hand, incl. proximal phalanges and knuckles) and "sum". Links only: the log has no pad entities."""
    S = TF.FH.SIDE_NAME[side] + "Hand"
    out = {k: 0.0 for k in ("palm", "thumb") + TF.FINGERS4}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b != obj or not a.startswith(S):
                continue
            ln = a[len(S):]
            key = "palm"
            if ln.startswith("Thumb"):
                key = "thumb"
            else:
                for f, B in TF.FB.items():
                    if ln.startswith(B) and ln[len(B):len(B) + 1] in ("3", "4"):
                        key = f
            out[key] += float(c["force"])
    out["sum"] = sum(out.values())
    return out


class WrapServo(Skill):
    """Per-digit force servo on a wrapped handle; holds the hand lane until blackboard[key + '_release'].
    Each digit d ramps its joints along dirs[d] at `rate` rad/s while its filtered force on obj is under floors[d], and eases back at
    `relax` rad/s above ceil * floors[d] (dead band in between: no chatter). Blackboard: <key>_ready (every digit >= ready_frac of its floor
    for ready_s), <key>_F (filtered forces incl. palm / sum), <key>_past. self.q = the present hand command."""
    name = "wrap_servo"

    def __init__(self, side, obj, q_start, dirs, *, floors=None, ceil=1.8, rate=0.6, relax=0.15, past_max=1.2, past_min=-0.05, tau_f=0.08,
                 ready_frac=0.8, ready_s=0.3, key="pw", name=None, log_every=0.0, past0=None, distal=True, stiff=None):
        self.side, self.obj, self.q0, self.dirs = side, obj, q_start, dirs
        self.floors = floors if callable(floors) else {**FLOORS, **(floors or {})}
        self.ceil, self.rate, self.relax, self.past_max, self.past_min = float(ceil), float(rate), float(relax), float(past_max), float(past_min)
        self.tau_f, self.ready_frac, self.ready_s, self.key, self.log_every = float(tau_f), float(ready_frac), float(ready_s), key, float(log_every)
        self.claims = (f"{side}_hand",)
        self.stiff = stiff           # hand stiffness channel while holding (1.0 = default, up to 1.5 = co-contraction; finger deflection was the slip)
        self.distal = bool(distal)   # fingers servo on their middle + distal phalanx force (digit_forces), not on the whole finger
        self.past0 = past0          # {digit: rad} fixed start over-close (e.g. a locked thumb with floor 0), or a callable(ctx)
        if name:
            self.name = name

    def start(self, ctx):
        q0 = self.q0(ctx) if callable(self.q0) else self.q0
        self.dirs = self.dirs(ctx) if callable(self.dirs) else self.dirs
        self.dirs = {k: dict(v) for k, v in self.dirs.items()}
        self.q0 = {**q0, **commanded(ctx, list(q0))}
        self.q = dict(self.q0)
        if callable(self.floors):
            self.floors = dict(self.floors(ctx))
        p0 = (self.past0(ctx) if callable(self.past0) else self.past0) or {}
        self.past = {d: float(p0.get(d, 0.0)) for d in self.dirs}
        self.F, self.t_ok, self.t_log = None, None, ctx.t
        self.t_expected_end = ctx.t + 1e6
        ctx.mark(skill=self.name, event="start")

    def step(self, ctx):
        f = digit_forces(ctx, self.side, self.obj) if self.distal else TF.grip_forces(ctx, self.side, self.obj)
        a = 1.0 if self.F is None else min(1.0, ctx.dt / max(self.tau_f, ctx.dt))
        self.F = f if self.F is None else {k: self.F[k] + a * (f[k] - self.F[k]) for k in f}
        F = self.F
        for d in self.dirs:
            fl = self.floors.get(d, 0.0)
            if F[d] < fl:
                self.past[d] = min(self.past_max, self.past[d] + self.rate * ctx.dt)
            elif F[d] > self.ceil * fl:
                self.past[d] = max(self.past_min, self.past[d] - self.relax * ctx.dt)
        for d, w in self.dirs.items():
            for j, wj in w.items():
                self.q[j] = self.q0.get(j, 0.0) + wj * self.past[d]
        write(ctx, self.q)
        for d in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{d}", 1.0)
        if self.stiff is not None:
            ctx.cmd.stiff(f"{self.side}_hand", float(self.stiff))
        ok = all(F[d] >= self.ready_frac * self.floors.get(d, 0.0) for d in self.dirs)
        self.t_ok = (ctx.t if self.t_ok is None else self.t_ok) if ok else None
        bb = ctx.blackboard
        if self.t_ok is not None and ctx.t - self.t_ok >= self.ready_s and not bb.get(self.key + "_ready"):
            bb[self.key + "_ready"] = True
            ctx.mark(skill=self.name, event="ready", F={k: round(v, 1) for k, v in F.items()}, past={d: round(v, 2) for d, v in self.past.items()})
        bb[self.key + "_F"], bb[self.key + "_past"], bb[self.key + "_q"] = dict(F), dict(self.past), dict(self.q)
        if self.log_every and ctx.t - self.t_log >= self.log_every:
            self.t_log = ctx.t
            print(f"PW t {ctx.t:.2f} F", {k: round(v) for k, v in F.items()}, "past", {d: round(v, 2) for d, v in self.past.items()}, flush=True)
        return Status.DONE if bb.get(self.key + "_release", False) else Status.RUNNING


def contact_table(ctx, side, obj, hc, tip, palm_face):
    """Per hand link: (force N, mean station mm along `tip` from the handle centre `hc`, mean azimuth deg about the handle axis; 0 = the
    tool's palm face) of its contacts on obj this tick (tool-frame hc / tip / palm_face as in ToolFist). Links only: the log has no pads."""
    o = ctx.scene.obj(obj)
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    hc, tip, pf = np.asarray(hc, float), TF.unit(tip), TF.unit(palm_face)
    sd = np.cross(tip, pf)
    S = TF.FH.SIDE_NAME[side] + "Hand"
    acc = {}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b != obj or not a.startswith(S) or "point" not in c:
                continue
            pl = R.T @ (np.asarray(c["point"], float) - p) - hc
            fN = float(c["force"])
            e = acc.setdefault(a[len(S):] or "palm", [0.0, 0.0, 0.0, 0.0])
            e[0] += fN; e[1] += fN * float(pl @ tip); e[2] += fN * float(pl @ pf); e[3] += fN * float(pl @ sd)
    return {k: (round(v[0], 1), round(1e3 * v[1] / max(v[0], 1e-9)), round(math.degrees(math.atan2(v[3], v[2])))) for k, v in acc.items() if v[0] > 0.05}


def pick_steps(side, obj, grasp_fn, *, key="pw", prefix=None, after=None, allow=(), via=0.10, hover=0.03, over=0.006, palm_N=2.0,
               T_reach=2.4, T_down=0.8, T_close=0.6, floors=None, stiff=1.5, ceil=2.5, thumb_lock=0.25, reach_tol=(6.0, 5.0), servo_kw=None):
    """StagePlan items of a palm-first power-wrap pick of a handle that is FREE underneath (>= ~6 cm for the closing fingers; benched on a stand):
      <prefix>_reach  Move, OPEN hand (g.q_open), collision-free (obj is not in `allow`), to `via` then `hover` m above the seat along the palm normal
      <prefix>_down   Move, guarded: ends as soon as the hand feels palm_N on obj (the palm / knuckles land on the handle; the rest carries it)
      <prefix>_close  Hand to g.q_fist in T_close
      <prefix>_wrap   WrapServo on the hand lane until blackboard[key + '_release'] (per-digit floors, hand stiffness `stiff`)
    grasp_fn(ctx) -> (g, G): g = plan(tf, ...), G = the wrist Pose at the grasp, e.g. tf.wrist_for(g.X, p_tool, R_tool); called once (cached).
    Gate the next arm step on blackboard[key + '_ready'] (every digit at >= 80 % of its floor for 0.3 s). `allow`: other bodies the hand may
    touch on the way down (the rest / stand). Returns the list of items; the lift is the caller's (SP.Move(..., held=obj))."""
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.kin import Pose
    from . import stageplan as SP
    prefix = prefix or f"{side}_{key}"
    hand = f"{side}_hand"

    def gg(ctx):
        bb = ctx.blackboard
        if key + "_g" not in bb:
            bb[key + "_g"] = grasp_fn(ctx)
        return bb[key + "_g"]

    def above(ctx, d):
        g, G = gg(ctx)
        a = np.asarray(G.R) @ g.tf_P
        return Pose(np.asarray(G.p) - d * a, G.R)

    def palm_on(ctx):
        return TF.FH.link_force(ctx, side, obj) > palm_N

    fl = {**FLOORS, **(floors or {})}

    def past0(ctx):
        return {"thumb": thumb_lock} if gg(ctx)[0].thumb_mode == "lock" else {}

    def floors_now(ctx):
        return {**fl, "thumb": 0.0} if gg(ctx)[0].thumb_mode == "lock" else fl

    servo = WrapServo(side, obj, lambda c: gg(c)[0].q_fist, lambda c: gg(c)[0].dirs, floors=floors_now, ceil=ceil, stiff=stiff, key=key,
                      name=f"{prefix}_wrap", past0=past0, **(servo_kw or {}))
    q_open = lambda c: gg(c)[0].q_open  # noqa: E731
    first = dict(after=after) if after is not None else {}
    return [
        SP.Move(f"{prefix}_reach", side, goals=lambda c: [above(c, via), above(c, hover)], hand_q=q_open, allow=(), T=T_reach, settle=True,
                reach_tol=reach_tol, **first),
        SP.Move(f"{prefix}_down", side, goals=lambda c: [above(c, -over)], hand_q=q_open, allow=(obj + "*",) + tuple(allow), T=T_down,
                after=f"{prefix}_reach_settle", step_opts=dict(until=palm_on), step_kw=dict(hold_s=0.2), reach_tol=(8.0, 6.0)),
        SP.Hand(f"{prefix}_close", side, lambda c: gg(c)[0].q_fist, T_close, lane=hand, after=f"{prefix}_down",
                kw=dict(efforts={f"{side}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")})),
        SP.Raw(Step(f"{prefix}_wrap", servo, lane=hand, after=f"{prefix}_close")),
    ]
