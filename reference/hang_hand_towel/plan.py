"""2026-12-09: hang_hand_towel v4 (bar 40 cm); the 12-08 plan re-tuned (bxp, xc, rot, hjf).
2026-12-08: the v3 plan + elbow-low re-pose (no wing), trapezoid path timing, joint-space home via (see DEFAULTS).
2026-12-08: hang_hand_towel v3 (towel bar y -0.06, top 37 cm over the table).
Release: _lib/clothrelease.py (ease 4 cm toward the bar while the pinch softens to 0.8 N, thumb first, index slides out along its own axis).
 The RIGHT hand picks the towel's near short hem
(_lib/clothpick.py gather pinch at the hem's refine zone), lifts it behind the bar (left of the bar's free end: a forearm
cannot cross the bar's plane under the bar), carries it over the bar beside the free end, then pulls down on the
person's side with the hand pitched 70 deg up (fingers forward-up, so the cloth leaves the pads towards the bar instead of
wrapping over the index: palm-down pulls slipped 4 of 4 in the bench), holds 1.5 s, lets go, retreats and goes home.
All poses from the towel's live vertices, the bar's constants and IK. Knobs: env HHT_KV (json), dev only; defaults =
the tuned bench run."""
import json, os, sys
from pathlib import Path
import numpy as np
for _p in (Path(__file__).resolve().parents[1],):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from _lib import clothpinch as CP  # noqa: E402
from _lib import clothpick as CK  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.reach import commanded  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402

# baked defaults (bench runs): firm pinch (Fh 7, cap 9), one slow path lift -> cross -> pull (10.8 s),
# pull-down 12 cm in front of the bar axis (the fingertip must not squeeze the bunched cloth against the bar), release = _lib/clothrelease.
DEFAULTS = dict(rzl=12, ly=-0.11, rh=1, mg=1, cf=1, cfw=0.01, zd=12, zf=35, Tl1=0.6, hold1=0.05, ph=0.0, Tp=7.0, Tl2=1.6, la2=70,
                la1=35, ca=60, rl=1, re=0.04, rFo=0.8, Fh=7.0, Fmax=9.0, yf=0.12, rsw=1, rTe=0.8, rse=0.05, rTt=0.2, ro=0.04, rot=20.0, rTo=1.0, rFs=99.0, Th=3.0, hvy=0.02,
                # 2026-12-08: no elbow-at-shoulder 'wing'. le / led: the lift->cross->pull joint spline is
                # sampled (4 per segment) and every sample whose elbow is < 9 cm below the shoulder is re-posed to the SAME hand pose with the elbow
                # 9 cm below it (lskip: samples already low stay as they were); release knots likewise (lr 7 cm, wrist / forearm comfort zones);
                # pr: smooth-trapezoid progress on the 10.8 s path (no long min-jerk near-still tails); hj: home via in joint space (shoulder flexes
                # forward to >= -15 deg and abducts <= 30 deg first: no upper arm on the chair back); faster soften / thumb / settle.
                le=-0.09, led=4, len=0, ler=1, lr=-0.07, lzf=45, lzp=60, pr=0.15, lzw=8, rTs=0.6, lskip=1, hj=1,
                # 2026-12-09 (v4 bar 40 cm): crossing x pinned to the v3 free end (bxp), towel centre 2 cm
                # toward the body (xc), smaller fingertip un-pitch in the slide-out (rot 20: rot 60 missed its IK and pressed the arm into the chest),
                # home via shoulder flex floor -25 (at -15 the fingertips swept the table edge).
                bxp=0.25, xc=0.40, hjf=-25.0,
                # 2026-12-09 (no elbow held behind the shoulder): pull end 4 cm higher (pz .24), less
                # finger pitch (th 30), hand yawed -30 deg about vertical from the crossing on (rz), re-pose with the elbow <= 3 cm behind the shoulder
                # (lb) and the shoulder-flex zone floor -30 (lsf): the elbow now sits under the shoulder through the pull and the let-go.
                pz=0.24, th=30, rz=-30.0, lb=0.03, lsf=-30.0,
                # (exact resumes from 14.6 s): the last two pull knots (lk 16) and the release knots re-posed for >= 4 mm upper-arm / chest
                # clearance (lcl2 / lclr; was 16 mm penetration, 89-135 N), swapped in after the path timing is fixed; their hand target 9 mm forward /
                # 7 mm up (ldy / ldz: where the arm-pressed hand had been); acceptance 6 mm (lep); home via shoulder flex <= 10 / abd <= 40 (hjc / hja:
                # no fingertip sweep over the table edge, no upper arm on the chest); home 3 s (Th).
                lcl2=0.004, lk=16, lep=0.006, lclr=0.004, ldy=0.009, ldz=0.007, hjc=10.0, hja=40.0)
KV = {**DEFAULTS, **json.loads(os.environ.get("HHT_KV", "{}"))}
SIDE, CLOTH = "R", "towel"


def g(k, d):
    return type(d)(KV[k]) if k in KV else d


_LE_ZONE = {"clav_elev": (-5, 15), "clav_prot": (-10, 15), "shoulder_flex": (-45, 120), "shoulder_abd": (-20, 60), "shoulder_rot": (-75, 55),
            "elbow_flex": (35, 135), "forearm_pron": (-70, 70), "wrist_flex": (-55, 55), "wrist_dev": (-10, 20)}
_LE_PREV = {}


def low_elbow(ctx, base_qpos, qd, tag="", ez=None, rel=False, cl=None, off=None):
    """Same hand pose, arm re-posed so the elbow sits >= |le| below the shoulder (no wing), joint excess beyond comfort
    zones penalised, kept near the previous re-posed knot (continuity). Returns a new knot dict (only the arm joints change)."""
    import mujoco
    from scipy.optimize import least_squares
    ez = g("le", 0.0) if ez is None else ez; m = ctx.kin.m; d = mujoco.MjData(m)
    names = [n for n in _LE_ZONE if SIDE + "_" + n in qd]
    adr = [int(m.jnt_qposadr[m.joint(SIDE + "_" + n).id]) for n in names]
    lim = np.array([m.jnt_range[m.joint(SIDE + "_" + n).id] for n in names])
    zlo = np.maximum(np.radians([_LE_ZONE[n][0] for n in names]), lim[:, 0] + np.radians(8))
    zhi = np.minimum(np.radians([_LE_ZONE[n][1] for n in names]), lim[:, 1] - np.radians(8))
    if rel and g("lzf", 0.0):                                                  # release knots: tighter wrist flex / dev zones
        for i_, n in enumerate(names):
            if n == "wrist_flex":
                zlo[i_], zhi[i_] = np.radians(-g("lzf", 0.0)), np.radians(g("lzf", 0.0))
            if n == "wrist_dev":
                zlo[i_], zhi[i_] = np.radians(-g("lzd", 8.0)), np.radians(g("lzd", 8.0) + 10)
    if rel and g("lzp", 0.0):
        for i_, n in enumerate(names):
            if n == "forearm_pron":
                zlo[i_], zhi[i_] = np.radians(-g("lzp", 0.0)), np.radians(g("lzp", 0.0))
    if g("lsf", 0.0):                                                          # shoulder-flex zone floor (no upper arm far behind the trunk)
        for i_, n in enumerate(names):
            if n == "shoulder_flex":
                zlo[i_] = max(zlo[i_], np.radians(g("lsf", 0.0)))
    if g("laf", 0.0):                                                          # shoulder-abd zone floor (upper arm off the chest side)
        for i_, n in enumerate(names):
            if n == "shoulder_abd":
                zlo[i_] = max(zlo[i_], np.radians(g("laf", 0.0)))
    LB = g("lb", 0.0)                                                          # elbow at most LB m behind the shoulder (forward = +y)
    zw = g("lzwr", 3.0) if rel else g("lzw", 3.0)
    q0 = np.asarray(base_qpos, float).copy()
    for n, a in zip(names, adr):
        q0[a] = qd[SIDE + "_" + n]
    N_ = "Right" if SIDE == "R" else "Left"
    bh, bs, be = m.body(N_ + "Hand").id, m.body(N_ + "Arm").id, m.body(N_ + "ForeArm").id
    d.qpos[:] = q0; mujoco.mj_kinematics(m, d)
    pT, RT = d.xpos[bh].copy(), d.xmat[bh].reshape(3, 3).copy()
    if off is not None:                                                        # late knots: hand target shifted (m, world)
        pT = pT + np.asarray(off, float)
    LCL = cl if cl is not None else (g("lclr", g("lcl", 0.0)) if rel else g("lcl", 0.0))   # min clearance upper arm <-> chest geoms (m); 0 = off
    if LCL:
        GA = [k for k in range(m.ngeom) if m.geom_bodyid[k] == bs and m.geom_contype[k]]
        GC = [k for k in range(m.ngeom) if m.geom_bodyid[k] == m.body("Chest").id and m.geom_contype[k]]
        ft_ = np.zeros(6)
        clr = lambda: min(mujoco.mj_geomDistance(m, d, a_, c_, 0.05, ft_) for a_ in GA for c_ in GC)
    dz0 = float(d.xpos[be][2] - d.xpos[bs][2]); by0 = float(d.xpos[bs][1] - d.xpos[be][1]); cl0 = clr() if LCL else 1.0
    x0 = q0[adr].copy()
    xp = _LE_PREV.get("x")
    if dz0 < ez - 0.005 and (not LB or by0 < LB) and cl0 >= LCL and not (rel and g("lrall", 0)) and (xp is None or g("lskip", 0)):
        return qd
    wk = g("lek", 0.3)
    def res(x, xref):
        d.qpos[:] = q0; d.qpos[adr] = x; mujoco.mj_kinematics(m, d)
        R = d.xmat[bh].reshape(3, 3)
        ex = np.maximum(0, x - zhi) + np.maximum(0, zlo - x)
        e_el = max(0.0, float(d.xpos[be][2] - d.xpos[bs][2]) - ez)
        e_b = max(0.0, float(d.xpos[bs][1] - d.xpos[be][1]) - LB) * g("lbw", 60.0) if LB else 0.0
        if LCL:                                                                # (residual vector unchanged when off: bit-identical to e1)
            e_c = max(0.0, LCL - clr()) * g("lclw", 300.0)
            return np.r_[(d.xpos[bh] - pT) * 300, (R - RT).ravel() * 15, ex * zw, e_el * 60, e_b, e_c, (x - xref) * wk]
        return np.r_[(d.xpos[bh] - pT) * 300, (R - RT).ravel() * 15, ex * zw, e_el * 60, e_b, (x - xref) * wk]
    best = None
    seeds = [x0] + ([xp] if xp is not None else [])
    rng = np.random.default_rng(int(g("les", 0)))
    seeds += [np.clip(x0 + rng.normal(0, 0.5, len(x0)), lim[:, 0], lim[:, 1]) for _ in range(int(g("len", 12)))]
    xref = xp if xp is not None else x0
    for xs in seeds:
        r = least_squares(res, xs, bounds=(lim[:, 0], lim[:, 1]), args=(xref,), max_nfev=300)
        if best is None or r.cost < best.cost:
            best = r
    x = best.x; d.qpos[:] = q0; d.qpos[adr] = x; mujoco.mj_kinematics(m, d)
    pe = float(np.linalg.norm(d.xpos[bh] - pT)); R = d.xmat[bh].reshape(3, 3)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(RT.T @ R) - 1) / 2, -1, 1))))
    dz1 = float(d.xpos[be][2] - d.xpos[bs][2]); by1 = float(d.xpos[bs][1] - d.xpos[be][1])
    print(f"LE {tag} clr {cl0*1e3:.0f} -> {(clr() if LCL else 1.0)*1e3:.0f} behind {by0:+.3f} -> {by1:+.3f} elbow dz {dz0:+.3f} -> {dz1:+.3f} hand err {pe*1e3:.1f} mm {ang:.1f} deg", " ".join(f"{n[:6]} {np.degrees(v):.0f}" for n, v in zip(names, x)), flush=True)
    if pe > g("lep", 0.004) or ang > g("lea", 3.0):                         # acceptance knobs (old defaults)
        return qd
    _LE_PREV["x"] = x.copy()
    out = dict(qd)
    for n, v in zip(names, x):
        out[SIDE + "_" + n] = float(v)
    return out


class _TrapPath(FH.JointPath):
    """JointPath with a smooth trapezoid progress (smootherstep velocity ramps of fraction r each end, cruise between):
    no long min-jerk near-still tails at the ends of a 10.8 s path."""
    r_ = 0.15
    late = None                                                                # [(dense index, knot)] swapped in AFTER the timing (S) is set

    def start(self, ctx):
        super().start(ctx)
        if self.late:
            for j_, kq in self.late:
                self.Q[j_ + 1] = [kq.get(n, self.Q[j_ + 1][k_]) for k_, n in enumerate(self.names)]
            for i_ in range(1, len(self.Q) - 1):
                self.Mt[i_] = (self.Q[i_ + 1] - self.Q[i_ - 1]) / max(self.S[i_ + 1] - self.S[i_ - 1], 1e-9)
        if g("lpS", 0):
            print("S11lh lift2 S", np.round(self.S, 4).tolist(), "t0", round(float(ctx.t), 3), flush=True)

    def progress(self):
        r, tau = self.r_, float(self.tau)
        V = 1.0 / (1.0 - r)
        B = lambda x: 2.5 * x ** 4 - 3.0 * x ** 5 + x ** 6
        if tau < r:
            return V * r * B(tau / r)
        if tau > 1.0 - r:
            return 1.0 - V * r * B((1.0 - tau) / r)
        return V * (0.5 * r + tau - r)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        V = CP.cloth_verts(ctx, CLOTH)
        z = np.array([0.0, 0.0, 1.0])
        c = V.mean(0)
        X = V[:, :2] - c[:2]
        w, E = np.linalg.eigh(X.T @ X)
        es = np.array([*E[:, 1], 0.0]); es = es if es[1] > 0 else -es            # long axis, into the towel (+y)
        er = np.cross(es, z)
        s_ = (V - c) @ es
        hemv = V[s_ < s_.min() + 0.006]
        hc = hemv[np.argmin(np.abs((hemv - c) @ er))]                              # the near short hem's centre (refine zone)
        p = hc + es * g("pin", 0.03); p[2] = float(V[:, 2].max())
        u = CP.unit(es + g("ux", 0.0) * er)
        a = CP.unit(es * g("ay", 0.6) - z * 0.8)
        pl = CP.plan_pinch(ctx, SIDE, p, z, u, w0=0.05, a=a, h=0.012, pre=0.06, via=(0.0, min(-0.12, -0.07 - float(p[1])), 0.06))
        q_home = commanded(ctx, list(pl["knots"][0].keys()))
        if g("rh", 0):                                                             # scapulohumeral rhythm (no shrug) for later solves
            ctx.kin.solve_defaults["rhythm"] = True
        if g("jc", 0.0):                                                           # GH abduction costlier (elbow down, no wing)
            ctx.kin.solve_defaults["joint_cost"] = {"shoulder_abd": g("jc", 0.0)}
        if g("cf", 0):                                                             # forearm / wrist comfort zones for later solves
            cfd = {"w": g("cfw", 3e-4)} if g("cfw", 0.0) else {}
            if g("zd", 0.0):
                cfd["zone_deg"] = {"wrist_dev": (-5.0, g("zd", 0.0)), "wrist_flex": (-40.0, g("zf", 40.0))}
            ctx.kin.solve_defaults["comfort"] = cfd or True
        Ob = ctx.info["constants"]["objects"]["bar"]; B = Ob.get("bar", Ob)
        bx0, by, bz, br = float(B["a"][0]), float(B["a"][1]), float(B["a"][2]), float(B["radius"])
        bx0 = g("bxp", 0.25)                                                       # v4: crossing / pull x pinned to the v3 free end (bar now 40 cm, free end x 0.20)
        P0 = np.asarray(pl["P_grasp"].p, float)                                    # wrist offsets = pad offsets (orientation kept)
        pg = p + z * 0.012
        top = bz + br
        hz = g("hz", 0.045)                                                        # pads above the bar top while behind / crossing
        xc = g("xc", bx0 + 0.17)                                                   # pad x over the bar (towel centred on the bar)
        lift = [(0.0, -0.01, 0.05), (0.0, 0.0, 0.5 * (top + hz - pg[2])), (0.0, g("ly", 0.0), top + hz - pg[2])]
        NL = bool(g("nl", 1))                                                      # pitched-hand lift (own knots)
        if NL:
            lift = lift[:1]
        steps, pinch = CK.pick_steps(SIDE, CLOTH, pl, lift=lift, T_lift=(g("Tl1", 0.8) if NL else g("Tl", 2.6)),
                                     hold_s=(g("hold1", 0.3) if NL else g("hold", 0.9)),
                                     pinch_kw=dict(F_hold=g("Fh", 4.0), F_max=g("Fmax", 10.0), verbose=0.0))
        from _lib import edgepinch as EP
        from hoigenbench.skills.kin import Pose  # noqa
        Rg = np.asarray(pl["P_grasp"].R, float); c_loc = Rg.T @ (pg - P0)

        def Rx(th):
            c_, s_ = np.cos(np.radians(th)), np.sin(np.radians(th))
            return np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]])
        yf, th = g("yf", 0.08), g("th", 70.0)
        T = [((bx0, by + 0.01, top + g("hc", 0.035)), 0.0),                 # pads at the free end, just behind the bar axis
             ((xc, by - yf, top + g("hc", 0.035)), 0.0),                    # over and in front of the bar
             ((xc, by - yf, top - 0.5 * g("pz", 0.20)), 0.6 * th),          # pull: fingers pitch up so the cloth leaves the pads toward the bar
             ((xc, by - yf - g("yp", 0.02), top - g("pz", 0.20)), th),
             ((xc, by - yf - g("rdy", 0.08), top - g("pz", 0.20) - g("rdz", 0.03)), g("ra", th))]        # retreat after the release
        if NL:                                                                    # pads up behind the bar with the fingers pitching up
            T = [((pg[0], pg[1] - 0.005 + 0.5 * g("ly", 0.0), 0.5 * (pg[2] + top + hz)), g("la1", 20.0)),
                 ((pg[0], pg[1] + g("ly", 0.0), top + hz), g("la2", 55.0)),
                 (T[0][0], g("ca", 55.0)), (T[1][0], g("cb", 60.0)), (T[2][0], max(0.6 * th, g("cb", 50.0)))] + T[3:]
        HB = bool(g("hb", 0))                                                     # home via a point back toward the body (not through the hanging towel)
        if HB:
            T = T + [((xc - g("hbx", 0.05), by - g("hby", 0.22), top - g("pz", 0.20) - g("hbz", 0.08)), 0.5 * th)]
        def Rz(a):
            c_, s_ = np.cos(np.radians(a)), np.sin(np.radians(a))
            return np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]])
        poses = []
        for i_, (c_w, ang) in enumerate(T):
            R_ = Rx(ang) @ Rg
            if NL and i_ >= 2:
                R_ = Rz(g("rz", 0.0)) @ R_
            if NL and i_ < 2 and g("rzl", 0.0):
                R_ = Rz(g("rzl", 0.0)) @ R_
            poses.append(type(pl["P_grasp"])(np.asarray(c_w, float) - R_ @ c_loc, R_))
        ko = FH.keep_outs(ctx, SIDE, table=False)
        TR = bool(g("tr", 0))
        sols = FH.chain(ctx, SIDE, poses, [pl["q_open"]] * len(poses), ko, seed=pl["knots"][-1], iters=200, trunk=TR, w_rot=g("wr", 0.5))
        kn = [EP.arm_only(ctx, SIDE, q, TR) for q, _ in sols]
        NK = 6
        _TrapPath.r_ = g("pr", 0.15)
        if g("le", 0.0) and g("led", 0):                                            # DENSE re-pose: sample the original joint spline kn1..kn5,
            import mujoco                                                          # re-pose each sample to the same hand pose (hand path kept)
            names_ = list(kn[0].keys()); Qk = np.array([[q_[n] for n in names_] for q_ in kn[:6]])
            m_ = ctx.kin.m; d_ = mujoco.MjData(m_); bh_ = m_.body(("Right" if SIDE == "R" else "Left") + "Hand").id
            adr_ = [int(m_.jnt_qposadr[m_.joint(n).id]) for n in names_]
            def _wp(i_):
                d_.qpos[:] = sols[i_][1].qpos; d_.qpos[adr_] = Qk[i_]; mujoco.mj_kinematics(m_, d_); return d_.xpos[bh_].copy()
            W_ = [_wp(i_) for i_ in range(6)]
            Sg = np.r_[0.0, np.cumsum([np.linalg.norm(W_[i_ + 1] - W_[i_]) + 0.02 * np.linalg.norm(Qk[i_ + 1] - Qk[i_]) for i_ in range(5)])]
            Mt_ = np.zeros_like(Qk)
            for i_ in range(1, 5):
                Mt_[i_] = (Qk[i_ + 1] - Qk[i_ - 1]) / max(Sg[i_ + 1] - Sg[i_ - 1], 1e-9)
            dense, base_ = [kn[0], kn[1]], []
            ns = int(g("led", 4))
            for j_ in range(1, 5):
                h_ = Sg[j_ + 1] - Sg[j_]
                for t_ in [(k_ + 1) / ns for k_ in range(ns)]:
                    h00, h10, h01, h11 = 2*t_**3 - 3*t_**2 + 1, t_**3 - 2*t_**2 + t_, -2*t_**3 + 3*t_**2, t_**3 - t_**2
                    qv = h00 * Qk[j_] + h10 * h_ * Mt_[j_] + h01 * Qk[j_ + 1] + h11 * h_ * Mt_[j_ + 1]
                    dense.append(dict(zip(names_, map(float, qv)))); base_.append(sols[j_ + 1][1].qpos if t_ > 0.5 else sols[j_][1].qpos)
            _LE_PREV.clear()
            dense = dense[:2] + [low_elbow(ctx, b_, q_, tag=f"d{i_}") for i_, (q_, b_) in enumerate(zip(dense[2:], base_))]
            kn = dense + kn[6:]
            NK = len(dense)
            _TrapPath.late = None
            if g("lcl2", 0.0):                                                     # late knots (dense index >= lk) re-posed for arm-chest clearance,
                _LE_PREV.clear()                                                   # swapped in after the path timing is fixed (earlier actions unchanged)
                _TrapPath.late = [(j_, low_elbow(ctx, base_[j_ - 2], dense[j_], tag=f"late{j_}", cl=g("lcl2", 0.0), off=(0.0, g("ldy", 0.0), g("ldz", 0.0)))) for j_ in range(int(g("lk", 16)), NK)]
        elif g("le", 0.0):                                                           # elbow-low re-pose of the path knots (same hand poses)
            _LE_PREV.clear()
            kn = [low_elbow(ctx, so.qpos, q_, tag=f"kn{i_}") if i_ >= int(g("le0", 2)) else q_ for i_, (q_, (_, so)) in enumerate(zip(kn, sols))]
        arm_t = (SIDE + "_arm",) + (("trunk",) if TR else ())
        print("S11 cross/pull/retreat err mm", [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols], "pg", np.round(pg, 3).tolist(), flush=True)
        arm = (SIDE + "_arm",)
        o = 2 if NL else 0
        if NL and g("mg", 0):                                                      # lift top -> cross -> pull in ONE path (no stops), retreat + home in one
            if g("rl", 0):                                                         # cloth release skill (_lib/clothrelease.py)
                from _lib import clothrelease as CR
                if g("le", 0.0) and g("ler", 1) and not getattr(CR, "_s11ld_wrapped", False):   # release / home-via knots elbow-low too
                    _k0 = CR._knots
                    def _kn_le(c, side, moves, **kw):
                        ks, fr = _k0(c, side, moves, **kw)
                        base = np.asarray(c.obs["mj_qpos"], float)
                        return ([low_elbow(c, base, q_, tag=kw.get("tag", "rl"), ez=g("lr", g("le", 0.0)), rel=True) for q_ in ks] if (g("lhv", 1) or kw.get("tag") != "home_via") else ks), fr
                    CR._knots = _kn_le; CR._s11ld_wrapped = True
                if g("rln", 0) and not getattr(CR, "_s11le_wrapped", False):            # tilt / slide frame from the palmar normal saved WHILE PINCHED
                    _lf0 = CR.live_frame                                               # (after the thumb opens, the opened thumb's pad made n swing run to run)
                    def _lf(c, side, finger="Index", distal=True):
                        fr = _lf0(c, side, finger, distal)
                        n0 = c.blackboard.get("cp_rl_n")
                        if n0 is not None:
                            n0 = np.asarray(n0, float); n_ = n0 - fr["f"] * float(n0 @ fr["f"]); n_ = n_ / max(np.linalg.norm(n_), 1e-9)
                            fr = dict(fr, n=n_, l=np.cross(fr["f"], n_))
                        return fr
                    CR.live_frame = _lf; CR._s11le_wrapped = True
                rs_, last = CR.release_steps(SIDE, CLOTH, pinch, after="lift2", anchor=lambda c: np.array([CR.live_frame(c, SIDE)["pad"][0], by, top]),
                                             ease=g("re", 0.0), ease_w=(0.0, g("rey", 0.0), g("rez", 0.0)), ease_tilt=g("ret", 0.0), T_ease=g("rTe", 1.0),
                                             thumb_first=bool(g("rtf", 1)), settle=g("rse", 0.3), out=g("ro", 0.09), out_w=(g("rox", 0.0), g("roy", 0.0), g("roz", 0.0)),
                                             out_tilt=g("rot", 0.0), sink=g("rsk", 0.0), T_out=g("rTo", 1.6), F_slow=g("rFs", 0.6), slow=g("rsl", 0.35), relax=(None if g("rrx", 0.0) < 0 else g("rrx", 0.0)), F_soft=(g("rFo", 0.0) or None), T_soft=g("rTs", 0.8), soft_with_ease=bool(g("rsw", 0)), T_thumb=(g("rTt", 0.0) or None))
                via = lambda c: CR._knots(c, SIDE, [((g("hvx", -0.18), g("hvy", -0.02), g("hvz", -0.10)), 0.0)], tag="home_via")[0]
                def _jvia(c):                                                      # joint-space home via: shoulder flexes forward first
                    q_ = commanded(c, list(kn[0].keys()))
                    q_[SIDE + "_shoulder_flex"] = max(q_[SIDE + "_shoulder_flex"], np.radians(g("hjf", -15.0)))
                    q_[SIDE + "_shoulder_abd"] = min(q_[SIDE + "_shoulder_abd"], np.radians(g("hja", 30.0)))
                    if "hjc" in KV:                                                # via flex ceiling (hand back toward the body before it goes down)
                        q_[SIDE + "_shoulder_flex"] = min(q_[SIDE + "_shoulder_flex"], np.radians(g("hjc", 0.0)))
                    if "hwf" in KV:                                                # via wrist-flex ceiling (wrist un-flexes as the hand leaves)
                        q_[SIDE + "_wrist_flex"] = min(q_[SIDE + "_wrist_flex"], np.radians(g("hwf", 40.0)))
                    if "hje" in KV:                                                # via elbow flex floor
                        q_[SIDE + "_elbow_flex"] = max(q_[SIDE + "_elbow_flex"], np.radians(g("hje", 0.0)))
                    return q_
                def pgate(c):                                                      # force-aware carry (slow while the finger pad is overloaded)
                    Ff = c.blackboard.get("cp_Ff") or (0.0, 0.0)
                    over = max(float(Ff[1]) - float(getattr(pinch, "F_goal", 4.0)), float(getattr(pinch, "F_goal", 4.0)) - float(Ff[0]) - 1.0)
                    return 1.0 if over < g("pgo", 1.0) else g("pgs", 0.2)
                return Plan(*(steps + [
                    Step("lift2", (_TrapPath if g("pr", 0.0) else FH.JointPath)(SIDE, lambda c: kn[0:NK], g("Tl2", 2.0) + g("Tc", 2.2) + g("Tp", 4.0), name="lift2", hold_s=g("ph", 1.5), claims=arm_t,
                                               gate=(pgate if g("pg", 0) else None), timeout_s=60.0), lane=SIDE, after="cp_lift")]
                    + rs_ + [Step("home", FH.JointPath(SIDE, lambda c: [dict(q_home, **(_jvia(c) if g("hj", 0) else via(c)[0])), q_home], g("Th", 2.6), name="home", hold_s=g("hh", 6.0)), lane=SIDE, after=last)]))
            steps += [
                Step("lift2", FH.JointPath(SIDE, lambda c: kn[0:NK], g("Tl2", 2.0) + g("Tc", 2.2) + g("Tp", 4.0), name="lift2", hold_s=g("ph", 1.5), claims=arm_t), lane=SIDE, after="cp_lift"),
                Step("release", CK.Release("cp"), lane="rel", after="lift2"),
                Step("home", FH.JointPath(SIDE, lambda c: [kn[6], (kn[7] if HB else pl["knots"][0]), q_home], 1.0 + 2.6, name="home", hold_s=g("hh", 6.0)), lane=SIDE, after="release")]
            if g("rs", 0):                                                         # separate retreat (fingers slide out of the cloth first), then home
                steps[-1:] = [Step("retreat", FH.JointPath(SIDE, lambda c: kn[6:7], g("Tr", 1.0), name="retreat", hold_s=g("rh_s", 0.1), claims=arm_t), lane=SIDE, after="release"),
                              Step("home", FH.JointPath(SIDE, lambda c: [(kn[7] if HB else pl["knots"][0]), q_home], 2.6, name="home", hold_s=g("hh", 6.0)), lane=SIDE, after="retreat")]
            return Plan(*steps)
        if NL:
            steps.append(Step("lift2", FH.JointPath(SIDE, lambda c: kn[0:2], g("Tl2", 2.0), name="lift2", hold_s=g("hold2", 0.3), claims=arm_t), lane=SIDE, after="cp_lift"))
        steps += [
            Step("cross", FH.JointPath(SIDE, lambda c: kn[o:o + 2], g("Tc", 2.2), name="cross", hold_s=0.2, claims=arm_t), lane=SIDE, after=("lift2" if NL else "cp_lift")),
            Step("pull", FH.JointPath(SIDE, lambda c: kn[o + 2:o + 4], g("Tp", 4.0), name="pull", hold_s=g("ph", 1.5), claims=arm_t), lane=SIDE, after="cross"),
            Step("release", CK.Release("cp"), lane="rel", after="pull"),
            Step("retreat", FH.JointPath(SIDE, lambda c: kn[o + 4:o + 5], 1.0, name="retreat", hold_s=0.1, claims=arm_t), lane=SIDE, after="release"),
            Step("home", FH.JointPath(SIDE, lambda c: [(kn[7] if HB else pl["knots"][0]), q_home], 2.6, name="home", hold_s=g("hh", 6.0)), lane=SIDE, after="retreat")]
        return Plan(*steps)
