"""standbal: standing reach with a plan-time balance check + pieces of a hand-to-hand pass of a held soft item (2026-12-10).
Opt-in: a NEW module, nothing else changes. Status per piece below
(SIM = exercised in sim dev runs; UNTESTED = written, never executed in a run).

Balance (balance v2 bodies; the stance monitor = hoigenbench.sim.stance: the required COP + v / omega0 inside the functional base):
  shift(ctx, q)                 UNCOMPENSATED COM shift (A/P, M/L; m) of a commanded posture q ({actuator: rad}; arm / trunk / hand
                                entries, the rest = the current command) from the quiet stance (init targets): what the ankles / hips
                                must cancel. Private model, legs as measured (the same quantity as stance.Balance._posture_com). SIM
  check_knots(ctx, knots, T)    per-knot predicted static margin (quiet COM + shift vs the functional base, + a hand load) and the
                                minimum-jerk peak rate of the shift between knots; ok / rows / worst. gate=True raises BalanceReject. SIM
  plan_balanced(ctx, plan_fn, knots_fn, T)   run any planner under trunk boxes (wide -> tight -> arm only, installed as
                                kin.solve_defaults["trunk_bounds"]); the first plan whose knots pass check_knots. SIM (pick reach)
  solve_checked(ctx, side, poses, hand_q, ...)   chained IK knots with the same box ladder. UNTESTED
  trunk_split / trunk_names / trunk_bounds; TrunkTo(q_trunk, T)   the trunk alone to a posture over T s (minimum jerk). UNTESTED
Contact with the scene is what actually ended the dev runs (a fingertip on a basket wall / dryer door at 42-115 N moves
the REQUIRED COP by > 100 mm and the monitor calls a step within 0.1 s): plan the path, do not only plan the knots:
  Clearance(ctx, side, hand_q, boxes)   hand link origins (+ forearm samples) vs static boxes along a joint-space knot path:
                                min_q, min_knots, best(paths) = the first path >= 15 mm clear, else the clearest. SIM
  box_clear / arm_points / arm_clear / hand_points   helpers. SIM.   static_boxes(ctx, obj)  UNTESTED
Cloth heap pick site:
  heap_site(V, u0)              site at the heap's CENTROID where both digits land on deep cloth (see its doc). SIM (2 of 3 starts held)
Pass (giver holds a cloth by a clothpick pinch, taker straddle-pinches the strand under the giver's pads, giver lets go):
  pinch_pose(loc, c, u, a)      wrist pose from an open-pinch shape (CP.open_shape tuple; replace its centre by the giver's LIVE pad)
  pass_search(ctx, giver, taker, locG, locT, boxes=...)   pass point + both hands' arm-only postures: IK error of both, the taker's
                                approach pose, hand-hand clearance, furniture keep-outs. SIM (plan-time; 4-14 feasible points)
  The step chain (carry via Clearance.best, taker CK.pick_steps(mode="straddle"), giver CR.release_steps) was tried in a dev
  plan: the pass completed on 1 of 3 starts and the taker's hold then slipped. NOT a finished skill.
"""
import math
import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose

from _lib import finehand as FH

ANKLES = ("R_ankle_plantar", "L_ankle_plantar")
QUIET_AP = 0.049            # the quiet COM ahead of the ankle midpoint (m; stance README / skills.standing COM_QUIET_AP_M)
FBOS = (-0.004, 0.146, -0.0995, 0.0995)
SIDE_NAME = {"L": "Left", "R": "Right"}
Z = np.array([0.0, 0.0, 1.0])


class BalanceReject(RuntimeError):
    pass


# ---- balance -------------------------------------------------------------------------------------------------------------------
def _frame(m, d):
    aR, aL = d.xanchor[m.joint(ANKLES[0]).id], d.xanchor[m.joint(ANKLES[1]).id]
    rgt = np.array([aR[0] - aL[0], aR[1] - aL[1], 0.0])
    rgt /= max(float(np.linalg.norm(rgt)), 1e-9)
    return 0.5 * (aR + aL), np.cross(Z, rgt), rgt


def _com(m, d):
    import mujoco
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    anchor, fwd, rgt = _frame(m, d)
    c = d.subtree_com[m.body("Hips").id] - anchor
    return np.array([float(c @ fwd), float(c @ rgt)])


def _skip_legs(names):
    return tuple(n for n in names if any(s in n for s in ("hip_", "knee", "ankle", "toe")))


def shift(ctx, q=None, ref=None):
    """Uncompensated COM shift (A/P, M/L; m) of posture q (dict; None = the current command) from `ref` (dict; None = init targets)."""
    kin = ctx.kin
    names = list(ctx.info["actuator_names"])
    legs = _skip_legs(names)
    cur = dict(zip(names, np.asarray(ctx.cmd.targets, float)))
    init = dict(zip(names, np.asarray(ctx.info["init_targets"], float)))
    out = []
    for tg in (dict(cur, **(q or {})), dict(init, **(ref or {}))):
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(tg, skip=legs)
        out.append(_com(kin.m, kin.d))
    kin.sync(ctx.obs["mj_qpos"])
    return out[0] - out[1]


def fbos(ctx):
    ex = (ctx.obs or {}).get("extra") or {}
    return tuple(float(v) for v in ex.get("stance_fbos", FBOS))


def box_margin(p, box):
    return float(min(p[0] - box[0], box[1] - p[0], p[1] - box[2], box[3] - p[1]))


def check_knots(ctx, knots, T=None, *, margin=0.020, rate=0.10, load=None, tag="sb", gate=False, verbose=True, start=None):
    """Plan-time balance check of a knot path (list of {actuator: rad}; each knot is merged over the previous one, the first over
    `start` or the current command). Per knot: the UNCOMPENSATED static margin = functional-base margin of quiet COM + shift (the
    balance controller cancels most of the shift: a pass here means the stance holds even if it cancelled nothing), plus `load` =
    (mass kg, world point | None) hanging from the hand. Between knots: the minimum-jerk peak rate of that shift,
    1.875 x |d shift| / segment time (T = total, split evenly, or a list). ok = every margin >= `margin` m and every rate <= `rate`
    m/s (the extrapolated COM c + v / omega0, omega0 ~3.2 /s: 0.10 m/s = 31 mm of margin). Returns {"ok", "rows", "worst"}."""
    box = fbos(ctx)
    q = dict(start or {})
    s_prev = shift(ctx, q or None)
    rows, n = [], len(knots)
    Ts = list(T) if isinstance(T, (list, tuple)) else ([float(T) / max(n, 1)] * n if T else [None] * n)
    ok = True
    for i, k in enumerate(knots):
        q.update(k)
        s = shift(ctx, q)
        p = np.array([QUIET_AP, 0.0]) + s
        if load:
            from hoigenbench.skills import standing as ST
            p = p + ST.load_shift(ctx, float(load[0]), load[1])
        mg = box_margin(p, box)
        v = 1.875 * float(np.linalg.norm(s - s_prev)) / Ts[i] if Ts[i] else 0.0
        good = mg >= margin and v <= rate
        ok &= good
        rows.append({"i": i, "shift_mm": np.round(1e3 * s, 1).tolist(), "margin_mm": round(1e3 * mg, 1), "rate_mm_s": round(1e3 * v, 1), "ok": bool(good)})
        s_prev = s
    worst = min(rows, key=lambda r: r["margin_mm"]) if rows else None
    if verbose:
        print(f"SB {tag} balance", "OK" if ok else "REJECT", "| shift mm (ap, ml), margin mm, rate mm/s:",
              [(r["shift_mm"], r["margin_mm"], r["rate_mm_s"]) for r in rows], flush=True)
    if gate and not ok:
        raise BalanceReject(f"{tag}: {worst}")
    return {"ok": bool(ok), "rows": rows, "worst": worst}


def trunk_names(ctx):
    arm = set(FH.arm_names(ctx.info, "R", False))
    return [n for n in FH.arm_names(ctx.info, "R", True) if n not in arm]


def trunk_split(ctx, knots):
    tn = set(trunk_names(ctx))
    return [{k: v for k, v in q.items() if k not in tn} for q in knots], [{k: v for k, v in q.items() if k in tn} for q in knots]


def trunk_bounds(ctx, flex=(-1.0, 5.0), lat=(-1.5, 1.5), rot=(-3.0, 3.0)):
    """ABSOLUTE trunk bounds for kin.solve(trunk_bounds=...) = start targets + the box (deg per spinal joint)."""
    from hoigenbench.skills import standing as ST
    return ST.trunk_box(ctx, {"flex": flex, "lat": lat, "rot": rot})


def solve_checked(ctx, side, poses, hand_q, *, T=None, seed=None, tag="sb", w_rot=0.5, margin=0.020, rate=0.10, load=None, err_mm=5.0,
                  boxes=({"flex": (-1.0, 12.0), "lat": (-4.0, 4.0), "rot": (-8.0, 8.0)}, {"flex": (-1.0, 5.0), "lat": (-1.5, 1.5), "rot": (-3.0, 3.0)}, None),
                  iters=150):
    """Chained IK knots with the trunk, balance-checked. Tries each trunk box in `boxes` (deg per spinal joint from the start
    targets; None = arm only) and returns the first whose knots pass check_knots AND reach within err_mm; else the best-reaching
    balanced one. -> (knots, errs mm, report dict with "box", "ok")."""
    from _lib import edgepinch as EP
    from hoigenbench.skills import standing as ST
    ko = FH.keep_outs(ctx, side, table=False)
    best = None
    for bx in boxes:
        tr = bx is not None
        kw = dict(trunk_bounds=ST.trunk_box(ctx, bx)) if tr else {}
        out, errs, q = [], [], seed
        for i, P in enumerate(poses):
            so = FH.solve(ctx, side, P, hand_q, ko, seed=q, iters=iters, trunk=tr, restarts=(i == 0 and seed is None), w_rot=w_rot, **kw)
            q = FH.arm_q(so, side, hand_q)
            out.append(EP.arm_only(ctx, side, q, True))
            errs.append(round(float(so.pos_err_true_m) * 1e3, 1))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        if not tr:                                           # arm only: the trunk entries stay at their start targets
            t0 = {n: float(ctx.info["init_targets"][list(ctx.info["actuator_names"]).index(n)]) for n in trunk_names(ctx)}
            out = [dict(k, **t0) for k in out]
        rep = check_knots(ctx, out, T, margin=margin, rate=rate, load=load, tag=f"{tag} box {bx}", verbose=False)
        rep["box"], rep["errs"] = bx, errs
        print(f"SB {tag} trunk box {bx}: err mm {errs} balance {'OK' if rep['ok'] else 'REJECT'} worst {rep['worst']}", flush=True)
        if rep["ok"] and max(errs) <= err_mm:
            return out, errs, rep
        if rep["ok"] and (best is None or max(errs) < max(best[1])):
            best = (out, errs, rep)
    if best is None:
        raise BalanceReject(f"{tag}: no balanced knot set")
    return best


class TrunkTo(Skill):
    """The trunk alone to q_trunk ({joint: rad}; None = its init targets) over T s (minimum jerk; T >= 5 s after a long lean)."""
    claims = ("trunk",)

    def __init__(self, q_trunk=None, T=5.0, name="trunk_to"):
        self.q1, self.T, self.name = q_trunk, float(T), name

    def start(self, ctx):
        names = list(ctx.info["actuator_names"])
        tn = trunk_names(ctx)
        self.t0 = float(ctx.t)
        q1 = self.q1(ctx) if callable(self.q1) else self.q1
        self.b = {n: float((q1 or {}).get(n, ctx.info["init_targets"][names.index(n)])) for n in tn}
        self.a = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in tn}

    def step(self, ctx):
        x = min(1.0, (ctx.t - self.t0) / max(self.T, 1e-3))
        u = x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
        for n in self.b:
            ctx.cmd.set(n, self.a[n] + u * (self.b[n] - self.a[n]))
        return Status.DONE if x >= 1.0 else Status.RUNNING


# ---- hand-vs-static clearance of a path ---------------------------------------------------------------------------------------
class Clearance:
    """Hand + forearm points (body origins and capsule ends of the side's hand links, wrist frame at hand_q) against static boxes
    [(centre, half-sizes)] in world axes. min_pose(P) / min_knots(knots, n) -> (clearance m (negative: inside), link name)."""

    def __init__(self, ctx, side, hand_q, boxes, r=0.009):
        self.ctx, self.side, self.hq, self.r = ctx, side, dict(hand_q), float(r)
        self.boxes = [(np.asarray(c, float), np.asarray(h, float)) for c, h in boxes]
        kin = ctx.kin
        m = kin.m
        self.hand = m.body(SIDE_NAME[side] + "Hand").id
        self.bids = [b for b in range(m.nbody) if m.body(b).name.startswith(SIDE_NAME[side] + "Hand")]
        self.names = [m.body(b).name for b in self.bids]

    def _pts(self):
        d = self.ctx.kin.d
        return np.array([d.xpos[b] for b in self.bids])

    def _min(self, pts):
        best = (1e9, "")
        for c, h in self.boxes:
            q = np.abs(pts - c) - h
            out = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0) - self.r
            i = int(np.argmin(out))
            if out[i] < best[0]:
                best = (float(out[i]), self.names[i])
        return best

    def min_q(self, q):
        kin = self.ctx.kin
        kin.sync(self.ctx.obs["mj_qpos"])
        cur = dict(zip(kin.actuator_names, np.asarray(self.ctx.cmd.targets, float)))
        kin.set_commanded({**cur, **self.hq, **q}, skip=_skip_legs(kin.actuator_names))
        kin._fk()
        r = self._min(self._pts())
        d = kin.d
        e, w = d.xpos[kin.m.body(SIDE_NAME[self.side] + "ForeArm").id], d.xpos[self.hand]
        cf = box_clear([e + u * (w - e) for u in (0.5, 0.75)], self.boxes, 0.04) if self.boxes else 1e9
        return (cf, "forearm") if cf < r[0] else r

    def best(self, paths, need=0.015, tag="path"):
        """The first knot path with min_knots clearance >= need, else the clearest: (knots, (clearance, link, seg))."""
        out = None
        for kn in paths:
            cl = self.min_knots(kn)
            print(f"SB {tag}: {len(kn)} knots clearance (m, link, seg)", cl, flush=True)
            if out is None or cl[0] > out[1][0]:
                out = (kn, cl)
            if cl[0] >= need:
                break
        return out

    def min_knots(self, knots, n=8, start=None):
        """Joint-space interpolation between knots (as FH.JointPath moves): the path's minimum clearance and where."""
        kin = self.ctx.kin
        cur = dict(zip(kin.actuator_names, np.asarray(self.ctx.cmd.targets, float)))
        a = dict(cur, **(start or {}))
        best = (1e9, "", -1)
        for i, k in enumerate(knots):
            b = dict(a, **k)
            for u in np.linspace(0.0, 1.0, n + 1)[1:]:
                c, nm = self.min_q({j: a[j] + u * (b[j] - a[j]) for j in k})
                if c < best[0]:
                    best = (c, nm, i)
            a = b
        kin.sync(self.ctx.obs["mj_qpos"])
        return best


def static_boxes(ctx, obj, parts=None):
    """World boxes [(centre, half)] of an a4_static object's box parts (task.yaml params.parts; yaw 0 objects)."""
    o = ctx.scene.obj(obj)
    pos = np.asarray(o.pos, float)
    prm = getattr(o, "params", None) or {}
    out = []
    for p in prm.get("parts", []):
        if p.get("type") == "box" and (parts is None or p.get("name") in parts):
            out.append((pos + np.asarray(p["pos"], float), np.asarray(p["size"], float)))
    return out


# ---- hand-to-hand pass ---------------------------------------------------------------------------------------------------------
def pinch_pose(loc, c_w, u, a):
    """Wrist pose with the open pinch's centre at c_w, pad axis (thumb -> finger) u and finger direction a (world)."""
    q_open, c_loc, u_loc, a_loc = loc
    u = np.asarray(u, float) / np.linalg.norm(u)
    a = np.asarray(a, float)
    a = a - u * float(a @ u)
    R = FH.frame(u_loc, u, a_loc, a / np.linalg.norm(a))
    return Pose(np.asarray(c_w, float) - R @ c_loc, R)


def hand_points(ctx, side, q):
    """World points of the side's hand bodies with the arm + hand at q (commanded FK, private model)."""
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    cur = dict(zip(kin.actuator_names, np.asarray(ctx.cmd.targets, float)))
    kin.set_commanded({**cur, **q}, skip=_skip_legs(kin.actuator_names))
    kin._fk()
    m = kin.m
    return np.array([kin.d.xpos[b] for b in range(m.nbody) if m.body(b).name.startswith(SIDE_NAME[side] + "Hand")])


def box_clear(pts, boxes, r=0.0):
    """Min signed distance (m; < 0 inside) of points to axis-aligned boxes [(centre, half)] minus r."""
    best = 1e9
    for c, h in boxes:
        q = np.abs(np.asarray(pts, float) - np.asarray(c, float)) - np.asarray(h, float)
        best = min(best, float((np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)).min()) - r)
    return best


def arm_points(ctx, side, q):
    """(hand link points, forearm axis samples) in world with the arm + hand at q (commanded FK, private model)."""
    P = hand_points(ctx, side, q)
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    cur = dict(zip(kin.actuator_names, np.asarray(ctx.cmd.targets, float)))
    kin.set_commanded({**cur, **q}, skip=_skip_legs(kin.actuator_names))
    kin._fk()
    e, w = kin.d.xpos[kin.m.body(SIDE_NAME[side] + "ForeArm").id].copy(), kin.d.xpos[kin.m.body(SIDE_NAME[side] + "Hand").id].copy()
    kin.sync(ctx.obs["mj_qpos"])
    return P, np.array([e + u * (w - e) for u in (0.0, 0.25, 0.5, 0.75, 1.0)])


def arm_clear(ctx, side, q, boxes, r_hand=0.012, r_fore=0.045):
    """Min clearance (m) of the hand links (r_hand) and the forearm axis (r_fore) from boxes with the arm + hand at q."""
    P, F = arm_points(ctx, side, q)
    return min(box_clear(P, boxes, r_hand), box_clear(F, boxes, r_fore))


def pass_search(ctx, giver, taker, locG, locT, *, boxes=(), box_clear_m=0.01, pre=0.0, xs=(-0.06, 0.0, 0.06, 0.12), ys=(0.02, 0.08, 0.14), zs=(1.10, 1.18, 1.26), drop=0.07,
                g_dirs=None, t_dirs=None, seedG=None, seedT=None, w_rotG=0.5, clear=0.012, tol_mm=4.0, ok_fn=None, diag=None, verbose=True, top=5):
    """Pass point search at the midline. For each candidate H (the GIVER's pinch centre, world) x giver finger direction x taker
    finger direction: arm-only IK of both hands (the giver's pinch centre at H, pads' axis horizontal and normal to its fingers;
    the taker's pinch centre `drop` m under H, its pad axis horizontal and normal to its own fingers, so it straddles the hanging
    strand), both errors <= tol_mm, the two hands' link points >= `clear` m apart. Score = errors + a small posture cost (distance
    from the current arm command). -> sorted list of dicts (H, aG, aT, qG, qT, errG, errT, clear_mm, score); [] = no pass point.
    Balance: arms only (trunk not in the IK); run check_knots on the result with the held load."""
    sgn = 1.0 if giver == "R" else -1.0
    if g_dirs is None:   # giver's fingers: down, down-forward, down-inward, forward-down
        g_dirs = [(-0.5 * sgn, 0.6, -0.6), (-0.6 * sgn, 0.7, -0.3), (-0.3 * sgn, 0.8, -0.5), (-0.8 * sgn, 0.0, -0.6), (-1.0 * sgn, 0.3, 0.0), (0.0, 0.5, -0.85), (0.0, 0.0, -1.0)]
    if t_dirs is None:   # taker's fingers: toward the giver's side, level / slightly up / forward-inward
        t_dirs = [(sgn * 0.7, 0.7, 0.0), (sgn * 0.5, 0.85, 0.0), (sgn * 0.85, 0.5, 0.0), (sgn, 0.3, 0.0), (sgn, 0.0, 0.0), (sgn * 0.7, 0.7, 0.3)]
    kb = [(c, h, ("upper", "forearm", "hand", "fingers"), 0.02, f"box{i}") for i, (c, h) in enumerate(boxes)]
    koG, koT = FH.keep_outs(ctx, giver, boxes=kb, table=False), FH.keep_outs(ctx, taker, boxes=kb, table=False)
    res = []
    for x in xs:
        for y in ys:
            for z in zs:
                H = np.array([x, y, z])
                bG = None
                for aG in g_dirs:
                    a = np.asarray(aG, float) / np.linalg.norm(aG)
                    for su in (1.0, -1.0):
                        u = np.cross(Z, a) if abs(a[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
                        u = su * u / np.linalg.norm(u)
                        so = FH.solve(ctx, giver, pinch_pose(locG, H, u, a), locG[0], koG, seed=seedG, iters=120, trunk=False, restarts=False, w_rot=w_rotG)
                        e = float(so.pos_err_true_m) * 1e3
                        if bG is None or e < bG[0]:
                            bG = (e, aG, su, FH.arm_q(so, giver, locG[0]))
                if bG is not None and boxes and arm_clear(ctx, giver, bG[3], boxes) < box_clear_m:
                    bG = (bG[0] + 500.0,) + bG[1:]
                if bG is None or bG[0] > tol_mm:
                    if diag is not None:
                        diag.append((H.round(3).tolist(), round(bG[0], 1), None, None))
                    continue
                ptsG = hand_points(ctx, giver, bG[3])
                bT = (1e9, None)
                for aT in t_dirs:
                    a = np.asarray(aT, float) / np.linalg.norm(aT)
                    for su in (1.0, -1.0):
                        u = su * np.cross(Z, a)
                        u /= np.linalg.norm(u)
                        so = FH.solve(ctx, taker, pinch_pose(locT, H - Z * drop, u, a), locT[0], koT, seed=seedT, iters=120, trunk=False, restarts=False, w_rot=0.5)
                        e = float(so.pos_err_true_m) * 1e3
                        qT = FH.arm_q(so, taker, locT[0])
                        ptsT = hand_points(ctx, taker, qT)
                        dmin = float(np.min(np.linalg.norm(ptsG[:, None, :] - ptsT[None, :, :], axis=2)))
                        if e + 1e3 * max(0.0, clear - dmin) < bT[0]:
                            bT = (e + 1e3 * max(0.0, clear - dmin), (round(e, 1), round(1e3 * dmin, 1)))
                        if e > tol_mm or dmin < clear or (ok_fn is not None and not ok_fn(bG[3], qT)) or (boxes and arm_clear(ctx, taker, qT, boxes) < box_clear_m):
                            continue
                        if pre:        # the taker's approach pose (pre m back along its fingers) must be reachable too
                            sp = FH.solve(ctx, taker, pinch_pose(locT, H - Z * drop - a * pre, u, a), locT[0], koT, seed=qT, iters=120, trunk=False, restarts=False, w_rot=0.5)
                            ep = float(sp.pos_err_true_m) * 1e3
                            if ep > 2.0 * tol_mm:
                                continue
                            e += 0.5 * ep
                        res.append({"H": H.round(4).tolist(), "aG": tuple(bG[1]), "suG": bG[2], "locG": locG, "aT": tuple(aT), "suT": su, "qG": bG[3], "qT": qT, "errG": round(bG[0], 1),
                                    "errT": round(e, 1), "clear_mm": round(1e3 * dmin, 1), "score": bG[0] + e - 0.2 * min(1e3 * dmin, 40.0)})
                if diag is not None:
                    diag.append((H.round(3).tolist(), round(bG[0], 1), bG[1], bT[1]))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    res.sort(key=lambda r: r["score"])
    if verbose:
        print(f"SB pass_search {giver}->{taker}: {len(res)} feasible;", [(r["H"], r["aG"], r["aT"], r["errG"], r["errT"], r["clear_mm"]) for r in res[:top]], flush=True)
    return res


# ---- heap pick site (both pads supported) ----------------------------------------------------------------------------------------
def heap_site(V, u0, *, centre=None, r=0.06, half_t=0.04, half_f=0.02, yaws=(0.0, 25.0, -25.0), n_sites=8, floor=None, verbose=True):
    """Pinch site on a cloth heap for a top-down gather pinch. centre None = the heap's CENTROID (the cloth object's `pos` is a
    reference point that can sit at the heap's edge: a dev run picked there and the thumb landed off the heap, cloth 1 cm deep
    under it, thumb 0 N / index 6.7 N at the gather -> a 4-vertex wisp). Among the highest vertices within r of the centre (sites
    >= 2 cm apart) and pad axes u = u0 turned by `yaws` deg about z, the one where BOTH digits land on deep cloth at nearly the same
    height: the thumb at p - u half_t, the finger at p + u half_f (measured tip offsets of the natural open pinch, w0 5 cm).
    score = centre height - 3 |z_thumb - z_finger| - 2 max(0, floor + 3 cm - lower digit's cloth) + 0.5 mm per vertex within 3 cm
    (<= 40). -> (p (z = the higher digit's cloth height), u, info)."""
    V = np.asarray(V, float)
    u0 = np.asarray(u0, float) / np.linalg.norm(u0)
    zf0 = float(V[:, 2].min()) if floor is None else float(floor)
    if centre is None:
        up = V[V[:, 2] > zf0 + 0.012]
        centre = (up if len(up) >= 10 else V).mean(0)

    def sz(q, rr=0.02):
        mm = np.linalg.norm(V[:, :2] - q[:2], axis=1) < rr
        return float(V[mm, 2].max()) if mm.any() else zf0
    idx = np.where(np.linalg.norm(V[:, :2] - np.asarray(centre, float)[:2], axis=1) < r)[0]
    taken, cands = [], []
    for i in idx[np.argsort(-V[idx, 2])]:
        p = V[i]
        if any(np.linalg.norm(p[:2] - q[:2]) < 0.02 for q in taken):
            continue
        taken.append(p)
        for yaw in yaws:
            c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            u = np.array([c * u0[0] - s * u0[1], s * u0[0] + c * u0[1], 0.0])
            zt, zf, zc = sz(p - u * half_t), sz(p + u * half_f), sz(p, 0.015)
            n3 = int((np.linalg.norm(V - p, axis=1) < 0.03).sum())
            sc = zc - 3.0 * abs(zt - zf) - 2.0 * max(0.0, zf0 + 0.03 - min(zt, zf)) + 0.0005 * min(n3, 40) - 0.00004 * abs(yaw)
            cands.append((sc, -len(cands), p, u, zt, zf, zc, n3, yaw))
        if len(taken) >= n_sites:
            break
    sc, _, p, u, zt, zf, zc, n3, yaw = max(cands, key=lambda t: t[:2])
    p = p.copy()
    p[2] = max(zt, zf)
    info = {"score": round(sc, 4), "z_thumb": round(zt, 3), "z_finger": round(zf, 3), "z_centre": round(zc, 3), "n3": n3, "yaw": yaw,
            "centre": np.round(np.asarray(centre, float)[:2], 3).tolist()}
    if verbose:
        print("SB heap_site p", np.round(p, 3).tolist(), "u", np.round(u, 2).tolist(), info, flush=True)
    return p, u, info


# ---- any planner under balance-checked trunk boxes -------------------------------------------------------------------------------
TRUNK_BOXES = ({"flex": (-1.0, 12.0), "lat": (-4.0, 4.0), "rot": (-8.0, 8.0)}, {"flex": (-1.0, 5.0), "lat": (-1.5, 1.5), "rot": (-3.0, 3.0)}, None)


def plan_balanced(ctx, plan_fn, knots_fn, T, *, boxes=TRUNK_BOXES, margin=0.020, rate=0.10, load=None, tag="sb", keep=True):
    """Run plan_fn(trunk: bool) under each trunk box (deg per spinal joint from the start targets, installed as
    ctx.kin.solve_defaults["trunk_bounds"] so EVERY IK solve inside respects it; None = arm only) and return the first plan whose
    knots (knots_fn(plan)) pass check_knots: (plan, report). No box passes -> the last plan with report["ok"] False (the caller
    decides: slow down or abort). keep=True leaves the winning box installed for the plan's later solves (lift, trim, release)."""
    from hoigenbench.skills import standing as ST
    old = ctx.kin.solve_defaults.get("trunk_bounds")
    out = None
    for bx in boxes:
        if bx is None:
            ctx.kin.solve_defaults.pop("trunk_bounds", None)
        else:
            ctx.kin.solve_defaults["trunk_bounds"] = ST.trunk_box(ctx, bx)
        pl = plan_fn(bx is not None)
        rep = check_knots(ctx, knots_fn(pl), T, margin=margin, rate=rate, load=load, tag=f"{tag} trunk box {bx}")
        rep["box"] = bx
        out = (pl, rep)
        if rep["ok"]:
            break
    if not keep:
        if old is None:
            ctx.kin.solve_defaults.pop("trunk_bounds", None)
        else:
            ctx.kin.solve_defaults["trunk_bounds"] = old
    return out
