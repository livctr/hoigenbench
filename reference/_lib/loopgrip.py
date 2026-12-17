"""Finger-loop tool grip (2026-12-08): the thumb through one loop of a pair of scissors and the
index finger's middle phalanx through the other, an open / close stroke driven by thumb-vs-index antagonism (the loops
transmit it; closed loop on the measured pivot angle), a draw from a holder and a lay-down. No glue: the scissors hang on
the two digits.

Plan-time (pure kinematics on the private model, no sim):
  G = solve_grip(kin, side, tool)            the grip: hand posture + the tool's pose in the wrist frame at pivot angle 0
  fam = stroke_family(kin, side, tool, G)    thumb postures over commanded pivot angles (index half rigid in the hand)
  ins = insert_family(kin, side, tool, G)    hand postures over insertion depth (tool fixed in space, hand backs out along -n)
  report(kin, side, tool, G, q, th)          min clearance hand-vs-tool (mj_geomDistance) and digit / loop numbers
Every solve penalises penetration of ANY hand geom with ANY tool geom, so a planned posture is never inside the tool.
Sim skills: Stroke (closed-loop open / close on the measured pivot angle), wrist_pose, tool_pose_now, hinge_deg.
`tool` = dict(name=<object>, part=<name>_part by default, hinge=<name>_hinge by default).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose

SIDE_NAME = {"R": "Right", "L": "Left"}
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
INDEX = ("index_mcp_abd", "index_mcp_flex", "index_pip_flex")
FREE_DIP, CURL_C = 2.0 / 3.0, 0.4                 # the tendon actuators: curl = pip + 0.4 dip, free-motion split dip = 2/3 pip (kin.set_commanded)
RETRO = (-0.564, 1.175)                           # thumb_retro tendon limit on cmc_abd - 0.5 cmc_flex (rad)
REST = ("middle_mcp_flex", "middle_pip_flex")
FOLLOW = {"middle_mcp_flex": ("ring_mcp_flex", "little_mcp_flex"), "middle_pip_flex": ("ring_pip_flex", "little_pip_flex")}


LOOP_C_OFF = {}   # 2026-12-12: opt-in {half: [x, y, z] m in that loop body's frame} added to loop_c (pins a take to an older ring's seat)


def _unit(v):
    v = np.asarray(v, float)
    return v / max(1e-12, float(np.linalg.norm(v)))


def _rotvec(r):
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(r, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


class _Model:
    """The private model with the hand's joints and the tool's free joint + hinge writable (state restored by close())."""

    def __init__(self, kin, side, tool):
        self.k, self.m, self.d, self.mj = kin, kin.m, kin.d, kin.mj
        self.side, self.S = side, SIDE_NAME[side]
        m = self.m
        self.q_save = self.d.qpos.copy()
        name = tool["name"]
        self.base, self.part = m.body(name).id, m.body(tool.get("part", f"{name}_part")).id
        jb = m.body_jntadr[self.base]
        assert m.jnt_type[jb] == 0, "loopgrip: the tool's base needs a free joint"
        self.adr_free = m.jnt_qposadr[jb]
        self.adr_hinge = m.jnt_qposadr[m.joint(tool.get("hinge", f"{name}_hinge")).id]
        self.hand = m.body(f"{self.S}Hand").id
        dips = tuple(f"{f}_dip_flex" for f in ("index", "middle", "ring", "little"))
        self.jn = {s: f"{side}_{s}" for s in THUMB + INDEX + REST + tuple(x for v in FOLLOW.values() for x in v) + dips}
        self.adr = {s: m.jnt_qposadr[m.joint(n).id] for s, n in self.jn.items()}
        self.rng = {s: m.jnt_range[m.joint(n).id].copy() for s, n in self.jn.items()}
        gb = lambda b: list(range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]))  # noqa: E731
        self.tool_geoms = gb(self.base) + gb(self.part)
        self.loops = {"base": [g for g in gb(self.base) if "loop" in m.geom(g).name],
                      "part": [g for g in gb(self.part) if "loop" in m.geom(g).name]}
        all_hand = [g for b in range(m.nbody) if m.body(b).name.startswith(f"{self.S}Hand") for g in gb(b)]
        self.hand_geoms = [g for g in all_hand if "pad" not in m.body(m.geom_bodyid[g]).name
                           or any(t in m.body(m.geom_bodyid[g]).name for t in ("Thumb", "Index"))]
        self.thumb_geoms = [g for g in self.hand_geoms if "Thumb" in m.geom(g).name]
        self.boxes = list(tool.get("rest_boxes") or [])      # [(centre, R, half)] in the tool base frame: what the tool rests on
        hg = [g for g in all_hand if m.geom_type[g] in (2, 3)]        # every capsule and pad sphere of the hand
        self.bx_g = np.array(hg, int)
        self.bx_r = np.array([m.geom_size[g][0] for g in hg])
        self.bx_h = np.array([m.geom_size[g][1] if m.geom_type[g] == 3 else 0.0 for g in hg])
        il = int(str(tool.get("index_link", "Index3"))[-1])     # opt-in tool["index_link"]="Index2": the PROXIMAL phalanx sits in the finger loop (default: the middle phalanx)
        self.g_i = m.geom(f"{self.S}HandIndex{il}_c0").id
        self.g_t = m.geom(f"{self.S}HandThumb3_c0").id
        self.b_i3, self.b_i4 = m.body(f"{self.S}HandIndex{il}").id, m.body(f"{self.S}HandIndex{il + 1}").id
        self.b_t3, self.b_tp = m.body(f"{self.S}HandThumb3").id, m.body(f"{self.S}HandThumb3_pad").id

    def close(self):
        self.d.qpos[:] = self.q_save
        self.k._fk()

    def set_hand(self, q):
        """q: {short joint name: rad}; the ring / little flexions follow the middle finger's."""
        for s, v in q.items():
            for f in (s,) + FOLLOW.get(s, ()):
                self.d.qpos[self.adr[f]] = v
                if f.endswith("_pip_flex"):                # tendon-coupled: the DIP follows at the free-motion split
                    self.d.qpos[self.adr[f.replace("_pip_", "_dip_")]] = FREE_DIP * v

    def wrist(self):
        self.mj.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.hand].copy(), self.d.xmat[self.hand].reshape(3, 3).copy()

    def set_tool(self, p_h, R_h, th):
        """Tool base at (p_h, R_h) in the wrist frame, pivot angle th (rad)."""
        pw, Rw = self.wrist()
        quat = np.zeros(4)
        self.mj.mju_mat2Quat(quat, (Rw @ R_h).reshape(-1))
        self.d.qpos[self.adr_free:self.adr_free + 3] = pw + Rw @ p_h
        self.d.qpos[self.adr_free + 3:self.adr_free + 7] = quat
        self.d.qpos[self.adr_hinge] = th
        self.mj.mj_kinematics(self.m, self.d)

    def loop_c(self, half):
        c = np.mean([self.d.geom_xpos[g] for g in self.loops[half]], axis=0)
        if LOOP_C_OFF.get(half) is not None:          # opt-in loop-centre offset in the loop body's frame (default: none)
            b = self.part if half == "part" else self.base
            off = np.asarray(LOOP_C_OFF[half], float)
            if LOOP_C_OFF.get(half + "_open") is not None:          # hinge-dependent: closed offset -> open offset over open_deg
                f = float(np.clip(abs(np.degrees(self.d.qpos[self.adr_hinge])) / float(LOOP_C_OFF.get("open_deg", 10.0)), 0.0, 1.0))
                off = (1.0 - f) * off + f * np.asarray(LOOP_C_OFF[half + "_open"], float)
            c = c + self.d.xmat[b].reshape(3, 3) @ off
        return c

    def digit(self, which):
        """(centre, distal unit axis) of the capsule that sits in a loop: index middle phalanx / thumb distal phalanx."""
        g, b0, b1 = (self.g_i, self.b_i3, self.b_i4) if which == "index" else (self.g_t, self.b_t3, self.b_tp)
        a = self.d.geom_xmat[g].reshape(3, 3)[:, 2]
        if a @ (self.d.xpos[b1] - self.d.xpos[b0]) < 0:
            a = -a
        return self.d.geom_xpos[g].copy(), a.copy()

    def clearance(self, geoms=None, dmax=0.006):
        """[(dist, hand geom, tool geom)] sorted, for pairs closer than dmax."""
        out = []
        for g in (geoms or self.hand_geoms):
            for t in self.tool_geoms:
                dist = self.mj.mj_geomDistance(self.m, self.d, g, t, dmax, None)
                if dist < dmax:
                    out.append((float(dist), self.m.geom(g).name, self.m.geom(t).name))
        return sorted(out)


def _hinge(x, lim):
    return max(0.0, x - lim)


def _box_dist(M):
    """Per hand geom (capsules, pad spheres): the smallest signed distance to the tool's rest boxes (tool frame)."""
    d = M.d
    c = d.geom_xpos[M.bx_g]
    ax = d.geom_xmat[M.bx_g].reshape(-1, 3, 3)[:, :, 2]
    pb, Rb = d.xpos[M.base], d.xmat[M.base].reshape(3, 3)
    best = np.full(len(M.bx_g), 1.0)
    for u in (-1.0, -0.5, 0.0, 0.5, 1.0):
        P = (c + (u * M.bx_h)[:, None] * ax - pb) @ Rb                  # sample points in the tool frame
        for bc, bR, bh in M.boxes:
            q = np.abs((P - bc) @ bR) - bh
            dist = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0) - M.bx_r
            best = np.minimum(best, dist)
    return best


def _box_pen(M, margin):
    if not M.boxes:
        return 0.0
    d_ = _box_dist(M)
    return float(np.sum((np.maximum(margin - d_, 0.0) / 0.0007) ** 2))


def rest_boxes(kin, tool, patterns):
    """The box geoms of the bodies matching `patterns` (what the tool lies on: a tray, a table top), as (centre, R, half)
    in the tool base frame at the private model's present state: pass as tool["rest_boxes"]."""
    import fnmatch
    m, d = kin.m, kin.d
    b = m.body(tool["name"]).id
    pb, Rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    out = []
    for g in range(m.ngeom):
        if m.geom_type[g] == 6 and any(fnmatch.fnmatch(m.body(m.geom_bodyid[g]).name, p) for p in patterns):
            out.append(((d.geom_xpos[g] - pb) @ Rb, Rb.T @ d.geom_xmat[g].reshape(3, 3), m.geom_size[g].copy()))
    return out


def _digit_terms(M, which, L, n, *, ang_free, t_lo, t_hi):
    """Cost of one digit vs its loop centre L (plane normal n): axis line through L, crossing inside [t_lo, t_hi] along
    the capsule, angle to n under ang_free."""
    c, a = M.digit(which)
    t = float((L - c) @ a)
    dist = float(np.linalg.norm((L - c) - t * a))
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ n)))))
    cost = (dist / 0.0015) ** 2 + (_hinge(t, t_hi) / 0.002) ** 2 + (_hinge(-t, -t_lo) / 0.002) ** 2 + (_hinge(ang, ang_free) / 4.0) ** 2
    return cost, dict(dist=dist, t=t, ang=ang)


def _pen(M, geoms, margin):
    c = 0.0
    for dist, _, _ in M.clearance(geoms, dmax=margin):
        c += ((margin - dist) / 0.0007) ** 2
    return c


def _reg(M, q, w=0.03, pref=None):
    c = 0.0
    for s, v in q.items():
        lo, hi = M.rng[s]
        mid = (pref or {}).get(s, 0.5 * (lo + hi))
        c += w * ((v - mid) / (hi - lo)) ** 2
        c += (_hinge(v, hi - math.radians(6)) / math.radians(2)) ** 2 + (_hinge(-v, -(lo + math.radians(6))) / math.radians(2)) ** 2
    if "thumb_cmc_abd" in q and "thumb_cmc_flex" in q:  # the retroposition tendon's range, 5 deg inside
        r = q["thumb_cmc_abd"] - 0.5 * q["thumb_cmc_flex"]
        c += (_hinge(r, RETRO[1] - 0.087) / 0.035) ** 2 + (_hinge(-r, -(RETRO[0] + 0.087)) / 0.035) ** 2
    return c


def solve_grip(kin, side, tool, *, finger_half="base", flip=False, blade_pref=(-1.0, 0.0, 0.0), w_blade=1.5, margin=0.0012,
               ang_index=12.0, ang_thumb=35.0, starts=6, seed=0, th0_deg=0.0, pref=None, x0=None, rest_min_deg=None, near=None, w_near=1.0, t_index=(-0.004, 0.004), t_thumb=(-0.008, 0.004),
               on_rest=False, rest_margin=0.002, verbose=False, q_min_deg=None, n_pref=None, w_n=1.0, ang_n=15.0):
    """The loop grip at pivot angle th0: {q: hand posture (short names), p_h, R_h: the tool base in the wrist frame,
    n_h: digit direction through the loops (wrist frame), info}. finger_half = the half whose loop takes the index.
    flip: digits point along -z of the tool instead of +z. blade_pref: wanted blade direction in the wrist frame
    (default distal: the blades continue the hand). Joints stay 6 deg inside their (anatomical) ranges.
    n_pref (opt-in; default None = unchanged): wanted digit direction through the loops (= the hinge axis) in the
    wrist frame, free within ang_n deg, weight w_n. The THUMB-UP seat passes the palm normal (see `palm_axes`)."""
    M = _Model(kin, side, tool)
    names = THUMB + INDEX + REST
    lo = np.array([M.rng[s][0] for s in names]); hi = np.array([M.rng[s][1] for s in names])
    th0 = math.radians(th0_deg)
    thumb_half = "part" if finger_half == "base" else "base"
    bp = _unit(blade_pref)
    npf = _unit(n_pref) if n_pref is not None else None
    if q_min_deg:                                      # (opt-in): per-joint lower bounds in deg, e.g. {"thumb_ip_flex": 0} (no thumb hyperextension)
        for i, s_ in enumerate(names):
            if s_ in q_min_deg:
                lo[i] = min(max(lo[i], math.radians(q_min_deg[s_])), hi[i] - 0.02)
    if rest_min_deg is not None:                       # the free fingers never hyperextend to dodge the tool
        for i, s_ in enumerate(names):
            if s_ in REST:
                lo[i] = max(lo[i], math.radians(rest_min_deg))

    def unpack(x):
        return dict(zip(names, x[:len(names)])), x[len(names):len(names) + 3], _rotvec(x[len(names) + 3:])

    def terms(x):
        q, p_h, R_h = unpack(x)
        M.set_hand(q)
        M.set_tool(p_h, R_h, th0)
        pw, Rw = M.wrist()
        n = Rw @ R_h[:, 2] * (-1.0 if flip else 1.0)
        ci, di = _digit_terms(M, "index", M.loop_c(finger_half), n, ang_free=ang_index, t_lo=t_index[0], t_hi=t_index[1])
        ct, dt = _digit_terms(M, "thumb", M.loop_c(thumb_half), n, ang_free=ang_thumb, t_lo=t_thumb[0], t_hi=t_thumb[1])
        blade = float(R_h[:, 0] @ bp)
        tether = 0.0
        if near is not None:                           # stay near a reference solution (stroke knots: one smooth family)
            dx = x - near
            tether = w_near * (float(np.sum(dx[:len(names)] ** 2)) + float(np.sum((dx[len(names):len(names) + 3] / 0.02) ** 2))
                               + float(np.sum((dx[len(names) + 3:] / 0.4) ** 2)))
        rest = _box_pen(M, rest_margin) if on_rest else 0.0
        seat = 0.0
        if n_pref is not None:                         # (opt-in): hinge axis toward a wrist-frame direction (thumb-up seat)
            an = math.degrees(math.acos(max(-1.0, min(1.0, float(R_h[:, 2] @ npf) * (-1.0 if flip else 1.0)))))
            seat = w_n * (_hinge(an, ang_n) / 4.0) ** 2
        return ci + ct + _pen(M, None, margin) + _reg(M, q, pref=pref) + w_blade * (1 - blade) + tether + rest + seat, di, dt, blade

    rng = np.random.default_rng(seed)
    best = None
    try:
        q_now = np.array([M.d.qpos[M.adr[s]] for s in names])
        for k in range(starts):
            if x0 is not None and k == 0:
                xs = np.asarray(x0, float).copy()
                xs[:len(names)] = np.clip(xs[:len(names)], lo, hi)
            else:
                qs = np.clip(q_now + rng.normal(0, 0.35, len(names)), lo + 0.12, hi - 0.12)
                # tool start: blades along the preference, loops under the index middle phalanx
                M.set_hand(dict(zip(names, qs)))
                pw, Rw = M.wrist()
                c, a = M.digit("index")
                ex = bp - (bp @ (Rw.T @ a)) * (Rw.T @ a)
                ez = (Rw.T @ a) * (-1.0 if flip else 1.0)
                ex = _unit(ex); ey = np.cross(ez, ex)
                R0 = np.stack([ex, ey, ez], 1)
                rv = _log(R0) + rng.normal(0, 0.15, 3)
                sy = 0.0205 if finger_half == "base" else -0.0205
                p0 = Rw.T @ (c - pw) - _rotvec(rv) @ np.array([-0.042, sy, 0.0025])
                xs = np.r_[qs, p0, rv]
            bnds = list(zip(lo, hi)) + [(None, None)] * 6
            r = minimize(lambda x: terms(x)[0], xs, bounds=bnds, method="L-BFGS-B", options=dict(maxiter=250))
            if verbose:
                print(f"LG start {k}: cost {r.fun:.3f}", flush=True)
            if best is None or r.fun < best.fun:
                best = r
        cost, di, dt, blade = terms(best.x)
        q, p_h, R_h = unpack(best.x)
        clr = M.clearance(dmax=0.004)[:4]
        rest_clr = float(_box_dist(M).min()) if M.boxes else None
    finally:
        M.close()
    return dict(rest_clr=rest_clr, q={s: float(v) for s, v in q.items()}, p_h=np.asarray(p_h, float), R_h=R_h, n_h=R_h[:, 2] * (-1.0 if flip else 1.0),
                finger_half=finger_half, flip=flip, x=best.x.copy(), th0=th0,
                info=dict(cost=float(cost), index=di, thumb=dt, blade=blade, clearance=clr))


def _log(R):
    th = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def stroke_family(kin, side, tool, G, th_deg=(-12, -6, 0, 8, 16, 24, 32, 40), *, margin=0.0008, ang_thumb=40.0):
    """Thumb postures over commanded pivot angles with the index half rigid in the hand (the thumb's distal axis through
    the thumb loop's centre at each angle). Returns {th_deg: (5 thumb joints rad)}, info rows."""
    M = _Model(kin, side, tool)
    lo = np.array([M.rng[s][0] for s in THUMB]); hi = np.array([M.rng[s][1] for s in THUMB])
    thumb_half = "part" if G["finger_half"] == "base" else "base"
    out, rows = {}, []
    order = sorted(th_deg, key=lambda a: abs(a - math.degrees(G["th0"])))
    try:
        M.set_hand(G["q"])
        sol = {math.degrees(G["th0"]): np.array([G["q"][s] for s in THUMB])}
        for th in order:
            near = min(sol, key=lambda a: abs(a - th))
            x_prev = sol[near]

            def cost(x, th=th, x_prev=x_prev):
                M.set_hand(dict(zip(THUMB, x)))
                # base-half fixed in the hand: when the index half is the part, the base pose follows the hinge
                M.set_tool(G["p_h"], G["R_h"], G["th0"])
                if G["finger_half"] == "part":
                    _fix_part(M, G, math.radians(th))
                else:
                    M.d.qpos[M.adr_hinge] = math.radians(th); M.mj.mj_kinematics(M.m, M.d)
                pw, Rw = M.wrist()
                n = Rw @ G["n_h"]
                c, dt = _digit_terms(M, "thumb", M.loop_c(thumb_half), n, ang_free=ang_thumb, t_lo=-0.009, t_hi=0.005)
                return c + _pen(M, M.thumb_geoms, margin) + _reg(M, dict(zip(THUMB, x))) + 0.5 * float(np.sum((x - x_prev) ** 2)), dt
            r = minimize(lambda x: cost(x)[0], x_prev, bounds=list(zip(lo, hi)), method="L-BFGS-B", options=dict(maxiter=200))
            sol[th] = r.x
            c, dt = cost(r.x)
            clr = M.clearance(M.thumb_geoms, dmax=0.004)[:1]
            rows.append(dict(th=th, cost=float(c), **dt, clr=clr[0] if clr else None))
            out[th] = r.x.copy()
    finally:
        M.close()
    return dict(sorted(out.items())), sorted(rows, key=lambda r: r["th"])


def _fix_part(M, G, th):
    """Keep the PART half where it is at G (index in the part's loop) and swing the base by the hinge change."""
    mj = M.mj
    p_part, R_part = M.d.xpos[M.part].copy(), M.d.xmat[M.part].reshape(3, 3).copy()
    M.d.qpos[M.adr_hinge] = th
    mj.mj_kinematics(M.m, M.d)
    p2, R2 = M.d.xpos[M.part].copy(), M.d.xmat[M.part].reshape(3, 3).copy()
    dR = R_part @ R2.T
    pb, Rb = M.d.xpos[M.base].copy(), M.d.xmat[M.base].reshape(3, 3).copy()
    quat = np.zeros(4)
    mj.mju_mat2Quat(quat, (dR @ Rb).reshape(-1))
    M.d.qpos[M.adr_free:M.adr_free + 3] = p_part + dR @ (pb - p2)
    M.d.qpos[M.adr_free + 3:M.adr_free + 7] = quat
    mj.mj_kinematics(M.m, M.d)


def insert_family(kin, side, tool, G, depths=(0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.038), *, margin=0.0012, centre_ahead=0.016):
    """Hand postures for backing the digits out of the loops: at depth lam the tool sits lam further along +n (digit
    direction) in the wrist frame; the digits' axes still pass through their loops while they cross, and nothing
    penetrates. Returns [(lam, q dict)], info rows. Insert = the reverse order."""
    M = _Model(kin, side, tool)
    names = THUMB + INDEX
    lo = np.array([M.rng[s][0] for s in names]); hi = np.array([M.rng[s][1] for s in names])
    thumb_half = "part" if G["finger_half"] == "base" else "base"
    out, rows = [], []
    try:
        M.set_hand(G["q"])
        x_prev = np.array([G["q"][s] for s in names])
        for lam in depths:
            def cost(x, lam=lam, x_prev=x_prev):
                M.set_hand(dict(zip(names, x)))
                M.set_tool(G["p_h"] + lam * G["n_h"], G["R_h"], G["th0"])
                pw, Rw = M.wrist()
                n = Rw @ G["n_h"]
                c = 0.0
                info = {}
                for which, half, tl in (("index", G["finger_half"], 0.0115), ("thumb", thumb_half, 0.0148)):
                    L = M.loop_c(half)
                    cc, a = M.digit(which)
                    t = float((L - cc) @ a)
                    dist = float(np.linalg.norm((L - cc) - t * a))
                    w = 1.0 if t < tl + centre_ahead else 0.0    # centred from centre_ahead BEFORE the tip reaches the loop's plane
                    c += w * (dist / 0.002) ** 2
                    info[which] = (round(t * 1000, 1), round(dist * 1000, 1))
                return c + _pen(M, None, margin) + _reg(M, dict(zip(names, x))) + 2.0 * float(np.sum((x - x_prev) ** 2)), info
            r = minimize(lambda x: cost(x)[0], x_prev, bounds=list(zip(lo, hi)), method="L-BFGS-B", options=dict(maxiter=200))
            x_prev = r.x
            c, info = cost(r.x)
            clr = M.clearance(dmax=0.004)[:1]
            q = dict(G["q"]); q.update(dict(zip(names, map(float, r.x))))
            out.append((lam, q))
            rows.append(dict(lam=lam, cost=float(c), **info, clr=clr[0] if clr else None))
    finally:
        M.close()
    return out, rows


def full_q(side, q):
    """Short-name posture -> ACTUATOR targets (pip -> the finger's curl tendon), ring / little following the middle finger."""
    out = {}
    for s, v in q.items():
        for f in (s,) + FOLLOW.get(s, ()):
            if f.endswith("_pip_flex"):
                out[f"{side}_{f.split('_')[0]}_curl"] = float(v) * (1.0 + CURL_C * FREE_DIP)
            else:
                out[f"{side}_{f}"] = float(v)
    return out


def thumb_at(fam, th_deg):
    """Thumb joints (5) at a commanded pivot angle, linear between the family's knots (clamped at its ends)."""
    ks = sorted(fam)
    th = min(max(th_deg, ks[0]), ks[-1])
    for a, b in zip(ks[:-1], ks[1:]):
        if a <= th <= b:
            u = (th - a) / (b - a)
            return (1 - u) * fam[a] + u * fam[b]
    return fam[ks[-1]]


def wrist_pose(G, p_tool, R_tool, lam=0.0) -> Pose:
    """Wrist pose that puts the grip on a tool whose base is at (p_tool, R_tool) in the world, backed out by lam."""
    R_w = np.asarray(R_tool, float) @ G["R_h"].T
    return Pose(np.asarray(p_tool, float) - R_w @ (G["p_h"] + lam * G["n_h"]), R_w)


def tool_pose_now(ctx, tool):
    o = ctx.scene.obj(tool["name"])
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def hinge_deg(ctx, tool) -> float:
    m = ctx.kin.m
    return math.degrees(float(ctx.obs["mj_qpos"][m.jnt_qposadr[m.joint(tool.get("hinge", tool["name"] + "_hinge")).id]]))


class Stroke(Skill):
    """Closed-loop open / close strokes by thumb-vs-index antagonism. The commanded pivot angle th_cmd moves at `rate`
    deg/s toward the far end of the family (open: its top, close: its bottom) until the MEASURED pivot angle passes the
    goal (open: >= q_open; close: <= q_shut), then dwells; the thumb follows the family at th_cmd, the index stays.
    strokes: number of open -> close cycles. gate(ctx, i) (optional) must hold before close i starts (e.g. the jaws are
    around the stalk). Facts -> blackboard[key]: list of dict(i, q_open, q_shut, t_open, t_shut, th_open, th_shut)."""
    name = "loop_stroke"

    def __init__(self, side, tool, fam, *, strokes=1, q_open=24.0, q_shut=1.5, rate=45.0, rate_close=None, dwell=0.15,
                 th_start=0.0, effort=None, key="lg_strokes", gate=None, name=None, timeout_s=None, squeeze_s=0.25, end="close",
                 start_phase="open"):
        self.side, self.tool, self.fam = side, tool, fam
        self.n, self.q_open, self.q_shut = int(strokes), float(q_open), float(q_shut)
        self.rate, self.rate_close, self.dwell = float(rate), float(rate_close or rate), float(dwell)
        self.th, self.effort, self.key, self.gate = (th_start if callable(th_start) else float(th_start)), effort, key, gate
        self.squeeze_s, self.end, self.start_phase = float(squeeze_s), end, start_phase
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s or (self.n * 2 * (70.0 / min(self.rate, self.rate_close) + 1.5) + 4.0)
        if name:
            self.name = name

    def start(self, ctx):
        if callable(self.fam):
            self.fam = self.fam(ctx)
        ks = sorted(self.fam)
        self.th_lo, self.th_hi = ks[0], ks[-1]
        self.i, self.phase, self.t_ph = 0, self.start_phase, ctx.t
        if callable(self.th):
            self.th = float(self.th(ctx))
        self.rec = []
        self.cur = dict(i=0)
        ctx.blackboard[self.key] = self.rec

    def _write(self, ctx):
        from hoigenbench.skills.reach import write
        write(ctx, full_q(self.side, hand_at(self.fam, self.th)))
        if self.effort is not None:
            for ch in ("thumb", "index"):
                ctx.cmd.effort(f"{self.side}_{ch}", self.effort)

    def step(self, ctx):
        q = hinge_deg(ctx, self.tool)
        dt = ctx.dt
        if self.phase == "open":
            self.th = min(self.th_hi, self.th + self.rate * dt)
            if q >= self.q_open or self.th >= self.th_hi:
                self.cur.update(q_open=q, t_open=ctx.t, th_open=self.th)
                self.phase, self.t_ph = "open_dwell", ctx.t
        elif self.phase == "open_dwell":
            if ctx.t - self.t_ph >= self.dwell and (self.gate is None or self.gate(ctx, self.i)):
                self.cur["q_open"] = max(self.cur["q_open"], q)
                if self.end == "open" and self.i >= self.n - 1:
                    self.rec.append(self.cur)
                    ctx.blackboard[self.key + "_th"] = self.th      # where the commanded angle stands (a later close starts here)
                    self._write(ctx)
                    return Status.DONE
                self.phase = "close"
        elif self.phase == "close":
            self.th = max(self.th_lo, self.th - self.rate_close * dt)
            if q <= self.q_shut or self.th <= self.th_lo:
                self.cur.update(q_shut=q, t_shut=ctx.t, th_shut=self.th)
                self.phase, self.t_ph = "shut_dwell", ctx.t
        elif self.phase == "shut_dwell":
            if ctx.t - self.t_ph >= self.squeeze_s:
                self.cur["q_shut"] = min(self.cur["q_shut"], q)
                self.rec.append(self.cur)
                print(f"LG stroke {self.i}: open {self.cur.get('q_open', float('nan')):.1f} deg (th {self.cur.get('th_open', float('nan')):.0f}) -> shut "
                      f"{self.cur['q_shut']:.2f} deg (th {self.cur['th_shut']:.0f}) in {self.cur['t_shut'] - self.cur.get('t_open', ctx.t):.2f} s", flush=True)
                self.i += 1
                if self.i >= self.n:
                    self._write(ctx)
                    return Status.DONE
                self.cur = dict(i=self.i)
                self.phase = "open"
        self._write(ctx)
        return Status.RUNNING


def report(kin, side, tool, G, q=None, th_deg=None, lam=0.0):
    """Plan-time numbers of a posture on the grip: min hand-tool clearances and the digits' loop terms."""
    M = _Model(kin, side, tool)
    try:
        M.set_hand(q or G["q"])
        M.set_tool(G["p_h"] + lam * G["n_h"], G["R_h"], G["th0"] if th_deg is None else math.radians(th_deg))
        return M.clearance(dmax=0.004)[:6]
    finally:
        M.close()


def open_family(kin, side, tool, G, th_deg=(-12, -6, 0, 8, 16, 24, 32, 40), *, w_near=1.0, **kw):
    """Whole-grip knots over commanded pivot angles: thumb AND index share the opening (the thumb alone runs out of
    range near 16 deg with the index fixed), each knot solved like the grip, tethered to its neighbour.
    Returns {th_deg: grip dict}, rows."""
    out, rows = {math.degrees(G["th0"]): G}, []
    for th in sorted(th_deg, key=lambda a: abs(a - math.degrees(G["th0"]))):
        if th in out:
            continue
        ref = out[min(out, key=lambda a: abs(a - th))]
        g = solve_grip(kin, side, tool, finger_half=G["finger_half"], flip=G["flip"], starts=1, x0=ref["x"], near=ref["x"],
                       w_near=w_near, th0_deg=th, w_blade=0.0, **kw)
        out[th] = g
    for th in sorted(out):
        i = out[th]["info"]
        rows.append(dict(th=th, cost=i["cost"], index=i["index"], thumb=i["thumb"], clr=i["clearance"][0] if i["clearance"] else None))
    return dict(sorted(out.items())), rows


def hand_at(fam, th_deg):
    """Hand posture (short names) at a commanded pivot angle, linear between the open_family knots (clamped)."""
    ks = sorted(fam)
    th = min(max(th_deg, ks[0]), ks[-1])
    for a, b in zip(ks[:-1], ks[1:]):
        if a <= th <= b:
            u = (th - a) / (b - a)
            return {s: (1 - u) * fam[a]["q"][s] + u * fam[b]["q"][s] for s in fam[a]["q"]}
    return dict(fam[ks[-1]]["q"])


def seat_report(ctx, side, tool, G):
    """Measured (sim state): per digit {dist: loop centre to the digit's axis line, t: crossing along the capsule from its
    centre (+ distal), ang: digit axis vs the tool's hole axis, in: the axis crosses inside the hole with the capsule's
    radius to spare}. Reads only."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    M = _Model(k, side, tool)
    thumb_half = "part" if G["finger_half"] == "base" else "base"
    n = M.d.xmat[M.base].reshape(3, 3)[:, 2] * (-1.0 if G["flip"] else 1.0)
    out = {}
    for which, half, r in (("index", G["finger_half"], 0.0083), ("thumb", thumb_half, 0.0055)):
        _, d_ = _digit_terms(M, which, M.loop_c(half), n, ang_free=90.0, t_lo=-1.0, t_hi=1.0)
        c, a = M.digit(which)
        L = M.loop_c(half)
        s_ = float((L - c) @ n) / max(1e-6, float(a @ n))      # where the axis line meets the loop's plane
        off = (c + s_ * a) - L
        hole = max(abs(float(off @ M.d.xmat[M.base].reshape(3, 3)[:, 0])), abs(float(off @ M.d.xmat[M.base].reshape(3, 3)[:, 1])))
        out[which] = dict(up=float(a[2]), dist=d_["dist"], t=d_["t"], ang=d_["ang"], s=s_, off=hole, inside=bool(hole < 0.011 and -0.012 < s_ < 0.02))
    return out


def insert_knots(kin, side, tool, G, depths=(0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.038), *, margin=0.003, ang_thumb=28.0,
                 w_near=1.0, **kw):
    """Whole-grip knots for backing the digits out of the loops (insert = reverse): at depth lam both digits cross their
    loops lam further toward their tips (beyond the tip: the axis still aims at the hole centre), the tool's pose in the
    wrist frame is free (the wrist may re-orient on the way in), the thumb is kept straighter (ang_thumb) and every
    clearance is pushed toward `margin`. Returns [(lam, grip dict)] starting with (0, G), rows."""
    out, rows = [(0.0, G)], []
    ti, tt = G["info"]["index"]["t"], G["info"]["thumb"]["t"]
    for lam in depths:
        ref = out[-1][1]
        g = solve_grip(kin, side, tool, finger_half=G["finger_half"], flip=G["flip"], starts=1, x0=ref["x"], near=ref["x"], w_near=w_near,
                       th0_deg=math.degrees(G["th0"]), w_blade=0.0, margin=margin, ang_thumb=ang_thumb, on_rest=True,
                       t_index=(ti + lam - 0.002, ti + lam + 0.004), t_thumb=(tt + lam - 0.002, tt + lam + 0.004), **kw)
        out.append((lam, g))
    for lam, g in out:
        i = g["info"]
        rows.append(dict(lam=lam, cost=i["cost"], index=i["index"], thumb=i["thumb"], clr=i["clearance"][0] if i["clearance"] else None, rest=g.get("rest_clr")))
    return out, rows


def env_clearance(ctx, side, knots, patterns, dmax=0.02):
    """Plan-time gate: per knot (actuator-target dicts, arm + hand) the smallest distance between any hand geom of `side`
    and the scene geoms whose BODY name matches a pattern (fnmatch), on the private model at the synced scene state.
    Returns [(dist, hand geom, scene geom)] per knot (dist = dmax when farther)."""
    import fnmatch
    k = ctx.kin
    m, d, S = k.m, k.d, SIDE_NAME[side]
    hand = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(f"{S}Hand")]
    env = [g for g in range(m.ngeom) if any(fnmatch.fnmatch(m.body(m.geom_bodyid[g]).name, p) for p in patterns)]
    out = []
    try:
        for q in knots:
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(q)
            best = (dmax, None, None)
            for g in hand:
                for e in env:
                    dist = k.mj.mj_geomDistance(m, d, g, e, dmax, None)
                    if dist < best[0]:
                        best = (float(dist), m.geom(g).name, m.geom(e).name)
            out.append(best)
    finally:
        k.sync(ctx.obs["mj_qpos"])
    return out


def in_hand(ctx, side, tool):
    """Measured pose of the tool's base in the wrist frame now: (p_h, R_h)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist(side)
    p, Rt = tool_pose_now(ctx, tool)
    return np.asarray(W.R).T @ (p - np.asarray(W.p)), np.asarray(W.R).T @ Rt


def wrist_for(ih, p_tool, R_tool) -> Pose:
    """Wrist pose that puts a tool held at the MEASURED in-hand pose ih = in_hand(...) at (p_tool, R_tool)."""
    p_h, R_h = ih
    R_w = np.asarray(R_tool, float) @ R_h.T
    return Pose(np.asarray(p_tool, float) - R_w @ p_h, R_w)


def relative_path(ctx, side, grips):
    """Wrist poses that replay the nominal knots `grips` (grip dicts; the first = where the hand is meant to be now)
    as increments from the wrist's CURRENT pose (withdrawing without first jumping to the nominal relation)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist(side)
    Wp, WR = np.asarray(W.p), np.asarray(W.R)
    g0 = grips[0]
    out = []
    for g in grips[1:]:
        # nominal wrist poses in the tool frame: X = T_hs^-1; increment D = X0^-1 X
        R0, p0 = g0["R_h"].T, -g0["R_h"].T @ g0["p_h"]
        R1, p1 = g["R_h"].T, -g["R_h"].T @ g["p_h"]
        Rd, pd = R0.T @ R1, R0.T @ (p1 - p0)
        out.append(Pose(Wp + WR @ pd, WR @ Rd))
    return out


# A feasible start for the SMPL-X neutral body's RIGHT hand on f8_scissors-class loops (22 mm holes): solve_grip's x
# (thumb 5, index 3, middle 2 joints, tool position 3, rotation vector 3 in the wrist frame); index in the BASE half's loop.
X0_R = [0.1226, 0.2645, 0.4108, 0.6526, -0.221, 0.0167, 0.9444, -0.0698, 0.4464, 0.3731, -0.1313, -0.0679, -0.0267, 1.0759, -2.3079, -0.3048]
GRIP_KW = dict(finger_half="base", flip=False, ang_index=22.0, ang_thumb=42.0, w_blade=4.0, rest_min_deg=10.0, margin=0.0025,
               pref={"index_pip_flex": 0.785, "index_mcp_flex": 0.785, "middle_mcp_flex": 1.05, "middle_pip_flex": 1.22})


def prepare(kin, side, tool, *, x0=None, rest=None, th_deg=(-18, -12, -6, 0, 8, 16, 24, 32, 40),
            depths=(0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.038), grip_kw=None, starts=8):
    """Everything a plan needs, solved on the private model at its present state (sync it to obs first): the grip (from
    x0, or `starts` random starts), the open / close family and the insert knots. rest = body-name patterns of what the
    tool lies on (their box geoms are kept clear by the grip and by every insert knot). ~20-40 s of plan time.
    Returns dict(G, fam, ins, tool, rows)."""
    kw = dict(GRIP_KW, **(grip_kw or {}))
    tool = dict(tool)
    if rest:
        tool["rest_boxes"] = rest_boxes(kin, tool, rest)
    G = solve_grip(kin, side, tool, x0=x0, starts=1 if x0 is not None else starts, on_rest=bool(rest), **kw)
    fk = {k: v for k, v in kw.items() if k in ("ang_index", "pref", "rest_min_deg", "q_min_deg", "n_pref", "w_n", "ang_n")}     # q_min_deg, n_pref / w_n / ang_n: opt-ins (all absent by default)
    fam, frows = open_family(kin, side, tool, G, th_deg, ang_thumb=45.0, margin=0.002, **fk)
    ins, irows = insert_knots(kin, side, tool, G, depths, **fk)
    return dict(G=G, fam=fam, ins=ins, tool=tool, rows=dict(fam=frows, ins=irows))


X0_R_TU = [0.0423, 0.2516, -0.1471, 0.7671, 0.1396, -0.159, 1.2877, -0.0679, 1.3134, 1.6136, -0.1281, -0.0649, -0.051, 1.1312, -2.6192, -0.4473]   # thumb-up take on the tray (trim_leaves scissors, body R hand)


def thumb_up_kw(kin, side, *, curl=True, ip_min_deg=8.0, w_n=3.0, ang_n=15.0):
    """grip_kw for `prepare` / `solve_grip` of the THUMB-UP seat: hinge axis within ang_n deg of the palm normal, the thumb IP flexed
    (>= ip_min_deg, never hyper-extended), the free fingers CURLED under the lower loop (curl=True: a fist, so the hand fits under a
    stalk and reads as a scissors grip, not a flat tray). Use with x0=X0_R_TU (right hand; other hands: starts=10)."""
    dist, vol, _ = palm_axes(kin, side)
    qm = {"thumb_ip_flex": ip_min_deg}
    pref = {"index_pip_flex": 0.3, "index_mcp_flex": 1.2, "middle_mcp_flex": 1.05, "middle_pip_flex": 1.22}
    if curl:
        qm.update(middle_mcp_flex=60.0, middle_pip_flex=80.0)
        pref.update(middle_mcp_flex=1.3, middle_pip_flex=1.5)
    return dict(n_pref=vol.tolist(), w_n=w_n, ang_n=ang_n, blade_pref=dist.tolist(), w_blade=1.0, pref=pref, q_min_deg=qm)


def palm_axes(kin, side):
    """(distal, volar = palm normal, radial = thumb side) unit vectors in the wrist frame, from the flat hand's own
    geometry (index / little MCP and middle fingertip positions at zero finger flexion on the private model)."""
    m, d, S_ = kin.m, kin.d, SIDE_NAME[side]
    q_save = d.qpos.copy()
    try:
        for j in range(m.njnt):
            if m.joint(j).name.startswith(f"{side}_") and any(t in m.joint(j).name for t in ("index", "middle", "ring", "little", "thumb")):
                d.qpos[m.jnt_qposadr[j]] = 0.0
        kin.mj.mj_kinematics(m, d)
        hb = m.body(f"{S_}Hand").id
        Rw, pw = d.xmat[hb].reshape(3, 3).copy(), d.xpos[hb].copy()
        loc = lambda n: Rw.T @ (d.xpos[m.body(n).id] - pw)  # noqa: E731
        dist = _unit(loc(f"{S_}HandMiddle1"))
        rad = loc(f"{S_}HandIndex1") - loc(f"{S_}HandLittle1" if _has(m, f"{S_}HandLittle1") else f"{S_}HandPinky1")
        rad = _unit(rad - (rad @ dist) * dist)
        vol = np.cross(rad, dist) if side == "R" else np.cross(dist, rad)
    finally:
        d.qpos[:] = q_save
        kin._fk()
    return dist, _unit(vol), rad


def _has(m, name):
    try:
        m.body(name)
        return True
    except Exception:
        return False
