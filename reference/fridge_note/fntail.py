"""fridge_note tail (2026-12-02 consolidation): the hand-over posture is the result of a closed two-arm
search (hosearch.Pair on armplan rows), FROZEN below as data (PAIR_*): no multi-start search
at run time. ONE measured-state solve remains (get_resolve, FT_RESOLVE): the carry peels the strip and the note turns
~13 deg in L's pinch, so at the hand-over the closed chain is re-solved once (pairsolve.Pair, LM from the frozen pair,
limit box 10 deg off every stop) with the MEASURED L grasp. R pre path: armplan plan_path, limit margin 10 deg.
Also: R / L rest via back over the lap above the table (no table / pad hits), rest IK seeded at the start joints.
Earlier versions: L thumb-back pulp takes the lifted note, R thumb-front pulp at a hand-over
(shared trunk), R sticks it on the door, presses, home; before that (after the real peel): L key pinch on the lifted note's near-left edge (R index still under it),
R index out, L turns the note to a hand-over pose, R pulp pinch on the near (bottom) edge, L lets go, R carries the note
to the door (bounded trunk), strip on, R lets go, R index press 2-3 N, R home. Poses from plan-time IK."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import finehand as FH  # noqa: E402
from _lib import pulppinch as PU  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import flatpick as FK  # noqa: E402
from _lib import armplan as AP  # noqa: E402
from _lib import posture as PO  # noqa: E402  (posture layer)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairsolve as PS  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
E = os.environ.get
g = lambda k, d: float(E(k, d))
TL = {"flex": g("FT_TF", 30.0), "rot": 15, "lat": 6}
TH_N = ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")
EFF = lambda s: {f"{s}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}

# Pair result (official run, spec "w,-40,0.028", limit margin 10 deg, score 0.55: L / R IK 0.05 mm),
# frozen as data. PAIR_GR: R thumb-front pulp grasp (wrist pose in the note frame); PAIR_H: note pose at the hand-over.
PAIR_TRUNK = {"Spine1_flex": 0.17591847534277796, "Spine1_lat": -0.0024586630750051217, "Spine1_rot": 0.0026319489180091377, "Spine2_flex": 0.027967762764188435, "Spine2_lat": -0.0023503736319512745, "Spine2_rot": 0.002445436241685124, "Chest_flex": 0.043268968413534205, "Chest_lat": 0.0008872409742830456, "Chest_rot": 0.002235241573036763}
PAIR_QL = {"L_clav_elev": -0.07601680471500757, "L_clav_prot": 0.22366310673433437, "L_shoulder_flex": 0.25103419893222295, "L_shoulder_abd": 1.2769069530370285, "L_shoulder_rot": 0.3102377553072674, "L_elbow_flex": 2.2103189002651478, "L_forearm_pron": 1.2054803779214909, "L_wrist_flex": -1.0401228165328256, "L_wrist_dev": -0.1671260815526367}
PAIR_QR = {"R_clav_elev": 0.04108163308565374, "R_clav_prot": -0.11136294832904883, "R_shoulder_flex": 0.2976164670935235, "R_shoulder_abd": 0.13093871000970533, "R_shoulder_rot": 0.6863693486431878, "R_elbow_flex": 2.0250639158311854, "R_forearm_pron": -1.3567146557852388, "R_wrist_flex": -0.6774666293828671, "R_wrist_dev": 0.34284130506130744}
PAIR_H = (np.array([-0.04834528040140927, -0.05535759718663829, 0.9608694375766873]),
          np.array([[0.856519876962868, 0.10293893456854772, 0.5057442793719037],
                    [0.27916735570598783, 0.7317823234983053, -0.6217396710228068],
                    [-0.4340959431688348, 0.6737196796630731, 0.5980489155236764]]))
PAIR_GR = (np.array([0.10197479495143773, -0.12015972764479596, 0.06446821707421717]),
           np.array([[0.22715534418714228, -0.5576349534385238, 0.7984007191322141],
                     [-0.3016235269959261, -0.8198046488968179, -0.48676851337129773],
                     [0.9259717585162945, -0.13024437166642147, -0.3544188286187125]]))
if os.environ.get("FT_PAIRF", "hs4.json"):    # hand-over search result (JSON) in place of the frozen pair
    import json as _json
    _J = _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("FT_PAIRF", "hs4.json"))))
    PAIR_TRUNK, PAIR_QL, PAIR_QR = dict(_J["trunk"]), dict(_J["qL"]), dict(_J["qR"])
    PAIR_H = (np.array(_J["H"][0]), np.array(_J["H"][1]))
    PAIR_GR = (np.array(_J["GR"][0]), np.array(_J["GR"][1]))
    PAIR_PB = float(_J["pb"]) if "pb" in _J else None
else:
    PAIR_PB = None
# R supination (Morrey 50) + L elbow (Morrey 130) only; L wrist / pronation left to the stop box (the full JBOX left L 8.4 mm off)
JBOX2 = {"R_forearm_pron": (math.radians(-g("FT_RSUP", 50.0)), math.radians(70)), "L_elbow_flex": (math.radians(35), math.radians(g("FT_RLEL", 130.0))),
         **({"R_elbow_flex": (math.radians(35), math.radians(g("FT_RREL", 130.0)))} if g("FT_RREL", 0.0) > 0 else {})}
JBOX = {"R_forearm_pron": (math.radians(g("FT_JRSUP", -40)), math.radians(70)), "L_forearm_pron": (math.radians(-45), math.radians(g("FT_JLPRO", 65))),
        "R_elbow_flex": (math.radians(35), math.radians(125)), "L_elbow_flex": (math.radians(35), math.radians(g("FT_JLEL", 122))),
        "R_wrist_flex": (math.radians(-g("FT_JWE", 50)), math.radians(g("FT_JWF", 48))), "L_wrist_flex": (math.radians(-g("FT_JWE", 50)), math.radians(g("FT_JWF", 48))),
        "R_wrist_dev": (math.radians(-14), math.radians(30)), "L_wrist_dev": (math.radians(-14), math.radians(30))}   # the hand-over search's ADL box


def unit(v):
    v = np.asarray(v, float); return v / max(1e-12, float(np.linalg.norm(v)))


def rotx(d):
    a = math.radians(d); ca, sa = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])


def rotz(d):
    a = math.radians(d); ca, sa = math.cos(a), math.sin(a)
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])


def door_R(lean, psi=0.0):
    if float(os.environ.get("FT_DROT", "0")) > 0:
        # lean about the note's OWN strip axis, then the in-plane turn on the door (D0 Rz(psi) Rx(-lean)); the old order
        # (D0 Rx(-lean) Rz(psi)) tilts about world x, so with psi != 0 the strip meets the door at one end: 2 of 10 patches (t2)
        D0 = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        a, l = math.radians(psi), math.radians(-lean)
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        Rx = np.array([[1.0, 0, 0], [0, math.cos(l), -math.sin(l)], [0, math.sin(l), math.cos(l)]])
        return D0 @ Rz @ Rx
    s, c = math.sin(math.radians(lean)), math.cos(math.radians(lean))
    B = np.array([[1.0, 0, 0], [0, s, -c], [0, c, s]])
    a = math.radians(psi)
    return B @ np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def hand(side, idx, th, others=(1.35, 1.3)):
    q = {f"{side}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", others[0]), ("curl", others[1]), ("mcp_abd", 0.0))}
    q.update({f"{side}_index_mcp_flex": idx[0], f"{side}_index_curl": idx[1], f"{side}_index_mcp_abd": 0.0})
    q.update({f"{side}_thumb_{j}": v for j, v in zip(TH_N, th)})
    return q


def note(c):
    o = c.scene.obj("note"); return np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()


def wrist_now(c, side):
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k._fk()
    W = k.wrist(side)
    return np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()


def place(G, p, R):
    return Pose(p + R @ G[0], R @ G[1])


def stuck(c, what):
    return sum(1 for x in c.obs["contacts"] if ("patch" in x["a"] and x["b"].startswith(what)) or ("patch" in x["b"] and x["a"].startswith(what)))


def kgeo(c, q, side):
    """key pinch point on the index middle phalanx's radial side (+0.5 mm) and unit index -> thumb, wrist frame."""
    Sd = FH.SIDE_NAME[side]
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.set_commanded(q); k._fk()
    W = k.wrist(side); Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
    loc = lambda p: WR.T @ (np.asarray(p, float) - Wp)
    a3, a4 = loc(k.body_pose(f"{Sd}HandIndex3").p), loc(k.body_pose(f"{Sd}HandIndex4").p)
    Bt = k.body_pose(f"{Sd}HandThumb3")
    tp = loc(np.asarray(Bt.p) + np.asarray(Bt.R) @ np.array([0.0024, 0, -0.0032]))
    ab = a4 - a3; t = float(np.clip(np.dot(tp - a3, ab) / np.dot(ab, ab), 0, 1)); m = a3 + t * ab
    rk = unit(tp - m)
    k.sync(c.obs["mj_qpos"])
    return m + rk * (0.0083 + 0.0005), rk, float(np.linalg.norm(tp - m))


def key_thumb(c, side, idx, target_gap=-0.0015, r_idx=0.0083):
    """grid search: thumb posture whose pad point lies target_gap off the index middle/distal phalanx surface, landing on
    its radial side (pad point projects inside Index3 -> Index4). Returns (th, gap, t)."""
    import itertools
    Sd = FH.SIDE_NAME[side]
    k = c.kin
    base = hand(side, idx, (0.8, 0.3, 0.3, 0.4, 0.5))
    k.sync(c.obs["mj_qpos"]); k.set_commanded(base); k._fk()
    best = None
    grids = [np.linspace(0.0, 1.2, 7), np.linspace(-0.1, 1.0, 6), np.linspace(-0.3, 1.2, 7), np.linspace(-0.15, 0.5, 6), np.linspace(-0.25, 0.75, 6)]
    for th in itertools.product(*grids):
        k.set_commanded({f"{side}_thumb_{j}": v for j, v in zip(TH_N, th)}); k._fk()
        a3, a4 = np.asarray(k.body_pose(f"{Sd}HandIndex3").p), np.asarray(k.body_pose(f"{Sd}HandIndex4").p)
        Bt = k.body_pose(f"{Sd}HandThumb3")
        tp = np.asarray(Bt.p) + np.asarray(Bt.R) @ np.array([0.0024, 0, -0.0032])
        ab = a4 - a3; t = float(np.dot(tp - a3, ab) / np.dot(ab, ab))
        if not 0.15 <= t <= 0.95:
            continue
        gap = float(np.linalg.norm(tp - (a3 + t * ab))) - r_idx
        cost = abs(gap - target_gap) + 0.002 * abs(t - 0.5)
        if best is None or cost < best[0]:
            best = (cost, th, gap, t)
    k.sync(c.obs["mj_qpos"])
    return best[1], best[2], best[3]


class Hold(Skill):
    """Hold the arm + hand command in force (writes the arm stiffness) until cond(ctx)."""
    name = "hold"

    def __init__(self, side, cond, stiff=1.0, name=None, timeout_s=30.0):
        self.side, self.cond, self.stf = side, cond, stiff
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s
        if name:
            self.name = name

    def start(self, ctx):
        pass

    def step(self, ctx):
        ctx.cmd.stiff(f"{self.side}_arm", self.stf)
        return Status.DONE if self.cond(ctx) else Status.RUNNING


class Flag(Skill):
    name = "flag"

    def __init__(self, fn):
        self.fn, self.claims = fn, ()

    def start(self, ctx):
        self.fn(ctx)

    def step(self, ctx):
        return Status.DONE


def build_tail(ctx, S, after_L=None, after_R=None):
    """Return the tail steps. after_L / after_R: the step names the L / R chains start after (None: start now)."""
    c = ctx
    out = []
    # ---- L PULP pinch THUMB-BACK (index on the front) on the near edge, left part (IK: 0.3 mm on the lifted note;
    # q2b: hand-over th 15 psi 20 at (-0.02, 0.0, 0.88): L 1.0 mm, R 0.7 mm, link origins 81 mm apart)
    koL = lambda cc: FH.keep_outs(cc, "L", other_arm=False, table=False)
    koR = lambda cc: FH.keep_outs(cc, "R", other_arm=False, table=False)
    # FT_DTKO 1 = table keep-out (upper arm / forearm / hand) on the R door + stick solves (without it the forearm on the table 70-104 N
    # held the door pre-pose 22 mm short, the stick then pushed 74 mm in 0.9 s, the note slid 34 mm up the door, 2 patches)
    koD = lambda cc: FH.keep_outs(cc, "R", other_arm=False, table=g("FT_DTKO", 0.0) > 0)
    psL = cL = uL = aL = bl = dinL = RL0 = GL = qLo = qLs = ps = cR = uR = aR = b = RR0 = GR = aRn = qRo = qRc = H = LEAN = Rd = st = CD = None

    def _geo(c):
        """Pinch shapes + poses computed when the tail starts (PulpShape.of depends on the posture at the call:
        built at t=0 the official run's R shape did not reach the hand-over, built at ~42.6 s it did)."""
        nonlocal psL, cL, uL, aL, bl, dinL, RL0, GL, qLo, qLs, ps, cR, uR, aR, b, RR0, GR, aRn, qRo, qRc, H, LEAN, Rd, st, CD
        if psL is not None:
            return
        psL = PU.PulpShape.of(c, "L", fingers=1)
        cL, uL, aL = psL.frame(0.002, approach=E("FT_LAPP", "distal"))
        bl = math.radians(g("FT_LB", 60.0))
        dinL = np.array([math.sin(bl), math.cos(bl), 0.0])
        RL0 = FH.frame(uL, np.array([0, 0, 1.0]), aL, dinL)
        gpL = (np.array([-0.038 + g("FT_LIN", 0.006), g("FT_LY", -0.01), 0.0]) if E("FT_LEDGE", "near") == "left"
               else np.array([g("FT_LX", -0.03), -0.038 + g("FT_LIN", 0.006), 0.0]))   # left-edge option
        GL = (gpL - RL0 @ cL, RL0)
        qLo = psL.q_open(0.001, g("FT_LOT", 0.008), g("FT_LOF", 0.014))
        qLs = psL.q_of(psL.close_step(psL.x(0.001), g("FT_LST", 0.003), g("FT_LSF", 0.005)))
        # ---- R pulp pinch (plan-time IK: hand-over Rx(+10) at (-0.04, 0.08, 0.82): L 0.0 mm, R 0.1 mm; door lean 22: 0.1 mm)
        ps = PU.PulpShape.of(c, "R", fingers=1)
        cR, uR, aR = ps.frame(0.002, approach=E("FT_RAPP", "distal"))
        b = math.radians(g("FT_PB", -40.0))
        RR0 = FH.frame(uR, np.array([0, 0, -1.0]), aR, np.array([math.sin(b), math.cos(b), 0.0]))
        GR = (np.array([g("FT_PX", 0.015), -0.038 + g("FT_PIN", 0.006), 0.0]) - RR0 @ cR, RR0)
        aRn = np.array([math.sin(b), math.cos(b), 0.0])
        if PAIR_PB is not None and g("FT_ARNJ", 1.0) > 0:   # approach of the FT_PAIRF grasp (else the old near-edge one)
            aRn = np.array([math.sin(math.radians(PAIR_PB)), math.cos(math.radians(PAIR_PB)), 0.0])
        qRo = ps.q_open(0.001, g("FT_POT", 0.008), g("FT_POF", 0.014))
        qRc = ps.q_of(ps.close_step(ps.x(0.001), g("FT_RST", 0.015), g("FT_RSF", 0.02)))
        ipm = math.radians(g("FT_IPMIN", -90.0))   # thumb IP hyperextension clamp (unclamped: -16 / -18 deg for ~10 s per hand)
        for dq in (qLo, qLs, qRo, qRc):
            for kk in list(dq):
                if kk.endswith("thumb_ip_flex"):
                    dq[kk] = max(float(dq[kk]), ipm)
        print("FT thumb ip (deg) Lo/Ls/Ro/Rc", [round(math.degrees(float(dq.get(sd + "_thumb_ip_flex", 0.0))), 1) for dq, sd in ((qLo, "L"), (qLs, "L"), (qRo, "R"), (qRc, "R"))], flush=True)
        H = (np.array([g("FT_HOX", -0.03), g("FT_HOY", 0.0), g("FT_HOZ", 0.86)]), rotz(g("FT_HOP", 15.0)) @ rotx(g("FT_HOT", 20.0)))   # plan-time probe (L-first shared trunk, rhythm on)
        LEAN = g("FT_LEAN", 30.0)
        Rd = door_R(LEAN, g("FT_PSI", -30.0))
        st = Rd @ np.array([0.0, 0.027, -0.0005])
        yface = float(c.info["constants"]["objects"]["door"]["regions"]["face"]["box_world"][0][1])   # from the scene (was 0.2295)
        CD = np.array([g("FT_DX", 0.05), yface - st[1], g("FT_DZ", 0.93)])


    def chain(cc, side, poses, hq, ko, trunk=False, tag="", comfort=None):
        ch = FH.chain(cc, side, poses, hq if isinstance(hq, list) else [hq] * len(poses), ko(cc), trunk=trunk,
                      **({"trunk_limit_deg": TL} if trunk else {}), **({"comfort": comfort} if comfort else {}))
        if g("FT_PPR", 1.0) > 0:   # posture of each solved knot (posture.py terms out of zone)
            for i, x in enumerate(ch):
                print(f"FT {tag} k{i} posture {PO.posture_cost(x[0], cc, side):.2f} {PO.flags_of(PO.posture_terms(x[0], cc, side))[:4]} "
                      f"el {math.degrees(x[0].get(side + '_elbow_flex', float('nan'))):.1f} pr {math.degrees(x[0].get(side + '_forearm_pron', float('nan'))):.1f}", flush=True)
            cc.kin.sync(cc.obs["mj_qpos"])
        print(f"FT {tag} errs", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
        return [x[0] for x in ch]

    def rest_knots(cc, side):
        """Way back to the lap rest = the START world wrist pose (init joints, current pelvis), solved under the
        CURRENT trunk (JointHome lands the init arm joints, which under the ~26 deg lean pressed the L hand 112 N into
        the thigh). Knots: a via out to the side, a hover 5 cm up, the rest + FT_RESTZ."""
        from hoigenbench.skills.reach import hand_actuators
        k = cc.kin
        an = list(cc.info["actuator_names"]); init = np.asarray(cc.info["init_targets"], float)
        k.sync(cc.obs["mj_qpos"]); k.set_commanded(init); k._fk()
        W = k.wrist(side); Wr, Rr = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
        k.sync(cc.obs["mj_qpos"]); k.set_commanded(cc.cmd.targets); k._fk()
        W0 = k.wrist(side); W0p = np.asarray(W0.p, float).copy(); W0R = np.asarray(W0.R, float).copy()
        k.sync(cc.obs["mj_qpos"])
        hq = {n: float(init[an.index(n)]) for n in hand_actuators(cc, side)}
        sx = -1.0 if side == "L" else 1.0
        hov = Wr + np.array([0.0, g("FT_HOVY", 0.0), g("FT_HOVZ", 0.05)])   # task v4: the table edge is above the rest hands: hover behind it (FT_HOVY < 0)
        via = 0.5 * (W0p + hov) + np.array([sx * g("FT_RVX", 0.04), g("FT_RVY", 0.03), 0.0])
        if (side == "R" and g("FT_RRV2", 1.0) > 0) or (side == "L" and g("FT_LRV2", 1.0) > 0):   # the L middle tip flicked the pad off the table 14 N
            # back over the lap ABOVE the table top first (the fingers reach ~0.15 m ahead of the wrist), then straight
            # down past the near edge (y 0) to the hover: the old via (half-way, 0.75 m) failed its IK by 55 mm and the
            # R pinky hit the table top 55 N for 0.13 s
            via = np.array([0.5 * (W0p[0] + Wr[0]), Wr[1] + (g("FT_RBY", 0.03) if side == "R" else g("FT_LBY", 0.0)), max(W0p[2], Wr[2] + g("FT_RBZ", 0.16))])
        Rv = Rr if (side == "L" and g("FT_LVR", 1.0) > 0) else slerp(W0R, Rr, 0.5)   # L at its rest orientation over the lap (fingertips 5 cm short of the pad's near edge)
        poses = [Pose(via, Rv), Pose(hov, Rr), Pose(Wr + np.array([0.0, 0.0, g("FT_RESTZ", 0.004)]), Rr)]
        if g("FT_REST3", 1.0) > 0:   # task v4: the rest hands are UNDER the table (start pose): straight back with the current
            # attitude (no finger swing through the note / pad), drop behind the near edge in the rest attitude, slide in under it
            tb = cc.info["constants"]["table"]
            yb = min(float(p_[1]) for p_ in tb["polygon"]); zu = float(tb["z_underside"])
            yk = yb - g("FT_RBK", 0.18)
            poses = [Pose(np.array([W0p[0] + sx * 0.02, min(W0p[1], yk), W0p[2]]), W0R),
                     Pose(np.array([Wr[0], yk, min(Wr[2] + 0.03, zu - g("FT_RUZ", 0.045))]), Rr),
                     Pose(Wr + np.array([0.0, 0.0, g("FT_RSLZ", 0.015)]), Rr),
                     Pose(Wr + np.array([0.0, 0.0, g("FT_RESTZ", 0.004)]), Rr)]
        ko = koL if side == "L" else koR
        kor = FH.keep_outs(cc, side, other_arm=False, table=True)
        if g("FT_RSEED", 1.0) > 0:
            # hover + rest IK seeded at the START arm joints (the warm-started chain from the door posture landed the
            # R arm 4 deg from its shoulder-rotation stop at the rest, same wrist pose, other elbow swivel)
            ia = {n: float(init[an.index(n)]) for n in an if n.startswith(side + "_") and n not in hq}
            ch = FH.chain(cc, side, poses[:1], [hq], kor, iters=150)
            for P_ in poses[1:]:
                s_ = FH.solve(cc, side, P_, hq, kor if g("FT_REST3", 1.0) <= 0 else ko(cc), seed=dict(ia), iters=150)
                ch.append((dict(FH.arm_q(s_, side, hq)), s_))
            cc.kin.sync(cc.obs["mj_qpos"])
        else:
            ch = FH.chain(cc, side, poses, [hq] * 3, kor, iters=150)
        print(f"FT {side}_rest errs", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], [np.round(1e3 * P_.p).astype(int).tolist() for P_ in poses], flush=True)
        return [x[0] for x in ch]

    def rest2_knots(cc, side, land_only=False):
        """Task v4 (FT_REST3=2): the hands rest UNDER the table (start pose), so come home through the START take-off posture
        (plan.py L_off / R_off: init arm + abd 0.3, rot -0.1, elbow +0.45, flex -0.4; hand pulled back and out behind the near
        edge, below the underside) = the take-off path reversed. Knots: a via FT_RVZ2 above the take-off wrist pose (IK under
        the current trunk, seeded at the take-off posture: back first, then down behind the edge), the take-off posture, the
        start posture. R carries the trunk back to its start joints; L lands later (land_only) with R's rest."""
        from hoigenbench.skills.reach import hand_actuators
        from hoigenbench.skills.kin import TRUNK
        an = list(cc.info["actuator_names"]); init = np.asarray(cc.info["init_targets"], float)
        hq = {n: float(init[an.index(n)]) for n in hand_actuators(cc, side)}
        arm = {n: float(init[an.index(n)]) for n in an if n.startswith(side + "_") and n not in hq}
        qoff = dict(arm)
        for j, v in (("shoulder_abd", 0.3), ("shoulder_rot", -0.1), ("elbow_flex", 0.45), ("shoulder_flex", -0.4)):
            qoff[f"{side}_{j}"] += v
        tr0 = {n: float(init[an.index(n)]) for n in TRUNK} if side == "R" else {}
        if land_only:
            return [dict(arm, **hq)]
        k = cc.kin
        k.sync(cc.obs["mj_qpos"]); k.set_commanded(cc.cmd.targets); k.set_commanded(dict(qoff, **hq)); k._fk()
        W = k.wrist(side); Wo, Ro = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
        k.sync(cc.obs["mj_qpos"])
        trm = {}
        if side == "R" and g("FT_RTR2", 0.0) > 0:   # the trunk goes back to its start joints over the via AND the take-off knot
            tg_ = np.asarray(cc.cmd.targets, float)   # (e1: 96 deg/s at 61.5 s with all of it on one knot); w1-w3: .get on the array
            cur = {n: float(tg_[an.index(n)]) for n in TRUNK}   # raised and silently ended the policy at 60.68 s (no rest)
            trm = {n: cur[n] + g("FT_RTR2", 0.0) * (tr0[n] - cur[n]) for n in TRUNK}
        sv = FH.solve(cc, side, Pose(Wo + np.array([0.0, g("FT_RVY2", 0.0), g("FT_RVZ2", 0.17)]), Ro), hq,
                      FH.keep_outs(cc, side, other_arm=False, table=True), seed=dict(qoff, **trm), iters=150)
        k.sync(cc.obs["mj_qpos"])
        print(f"FT {side}_rest2 via err {1e3 * sv.pos_err_m:.1f} mm, take-off wrist {np.round(1e3 * Wo).astype(int).tolist()}", flush=True)
        ks = [dict(FH.arm_q(sv, side, hq), **trm), dict(qoff, **hq, **tr0)]
        return ks + ([dict(arm, **hq, **tr0)] if side == "R" else [])

    # ---- FT_AREST 1 = collision-aware rests (armplan keep-outs + posture "adl"): L parks hovering over its thigh under
    # the leaned trunk (x0: the take-off posture pressed the belly 156 N for 6.2 s), the R rest carries the trunk back to its
    # start joints with the idle L re-solved (wrist kept in the world), then both hands land on their start joints.
    def _start_wrist(cc, side):
        an = list(cc.info["actuator_names"]); init = np.asarray(cc.info["init_targets"], float)
        k = cc.kin
        k.sync(cc.obs["mj_qpos"]); k.set_commanded(init); k._fk()
        W = k.wrist(side); P0, R0 = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
        k.sync(cc.obs["mj_qpos"])
        return P0, R0

    def _init_q(cc, side):
        from hoigenbench.skills.reach import hand_actuators
        an = list(cc.info["actuator_names"]); init = np.asarray(cc.info["init_targets"], float)
        hq = {n: float(init[an.index(n)]) for n in hand_actuators(cc, side)}
        arm = {n: float(init[an.index(n)]) for n in an if n.startswith(side + "_") and n not in hq
               and not any(x in n for x in ("hip", "knee", "ankle", "toe"))}
        return arm, hq

    class APath(FH.JointPath):
        """FH.JointPath on an armplan Result planned at start: T = max(Tmin, scale * planned T)."""
        def __init__(self, side, plan_fn, Tmin, scale, **kw):
            super().__init__(side, None, Tmin, **kw)
            self.plan_fn, self.Tmin, self.scale = plan_fn, float(Tmin), float(scale)

        def start(self, ctx):
            res = self.plan_fn(ctx)
            print(AP.table(res.report, self.name), flush=True)
            self.knots_fn = res.knots
            self.T = max(self.Tmin, self.scale * float(res.T))
            self.timeout_s = self.T + 4.0
            print(f"FT {self.name} armplan ok {res.ok} T plan {res.T:.2f} run {self.T:.2f} knots {len(res.knots)}", flush=True)
            super().start(ctx)

    def _rx(d):
        a = math.radians(d)
        return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])

    def _ap_seeded(arm, *a, **kw):
        """Armplan with the START arm posture added to the IK seeds (the L park goal converged 109 mm short from
        the hand-over posture's seeds; the start posture is in the goal's basin). The library is untouched."""
        orig = AP._seeds
        def seeds2(M, prob, q_prev):
            out = orig(M, prob, q_prev)
            if g("FT_ASEED", 1.0) > 0:
                qi = q_prev.copy()
                for j, n in enumerate(M.arm):
                    if n in arm:
                        qi[j] = arm[n]
                out.append(qi)
            return out
        AP._seeds = seeds2
        try:
            return AP.plan_path(*a, **kw)
        finally:
            AP._seeds = orig

    def a_lpark(cc):
        P0, R0 = _start_wrist(cc, "L")
        arm, hq = _init_q(cc, "L")
        qb = None
        if g("FT_ALQB", 0.0) > 0 and S.get("door_trunk"):   # the R door moves the trunk while L parks (FT_DAP's lean -4 deg
            # put the parked L hand against the table edge for 8 s): plan the park under the door's final trunk
            an_ = list(cc.info["actuator_names"]); qb = np.asarray(cc.cmd.targets, float).copy()
            for n, v in S["door_trunk"].items():
                qb[an_.index(n)] = v
            print("FT L park under the door trunk", {n: round(math.degrees(v), 1) for n, v in S["door_trunk"].items()}, flush=True)
        # the hover goal over the thigh is a narrow feasible pocket under the leaned trunk (table underside, hips, thigh): the
        # LM converges from the hand-over posture for some goals and not 3 mm away; try a small grid (goals_only = cheap IK),
        # take the reached goal of least posture cost + clearance shortfall, then plan the path to it
        rows = []
        if E("FT_APIN", ""):   # pinned dev choice "dy,dz,pitch,seed" (e.g. 0.06,0.04,10,0)
            dy, dz, pl, sd0 = (float(v) for v in E("FT_APIN").split(","))
            r = _ap_seeded(arm, cc, "L", [Pose(P0 + np.array([0.0, dy, dz]), _rx(-pl) @ R0)], hand_q=hq, trunk="fixed", posture="adl",
                           idle=None, seed=int(sd0), q_base=qb)
            print(f"FT L park PINNED goal dy {dy} dz {dz} pitch {pl} seed {int(sd0)}: ok {r.ok} min clear {float(r.report.get('min_clearance_mm') or -1e9):.1f}", flush=True)
            if r.ok:
                return r
        for dy in (g("FT_ADY", 0.06), 0.05, 0.07, 0.04, 0.08):
            for dz in (g("FT_ADZ", 0.04), 0.05, 0.06, 0.03):
                for pl in (g("FT_APL", 15.0), 10.0, 20.0):
                    goal = Pose(P0 + np.array([0.0, dy, dz]), _rx(-pl) @ R0)
                    r = _ap_seeded(arm, cc, "L", [goal], hand_q=hq, trunk="fixed", posture="adl", idle=None, goals_only=True, q_base=qb)
                    gg = r.report["goals"][0]
                    e = float(gg.get("err_mm", 1e9)); sl = float(gg.get("slack_mm") or 0.0); pc = float((gg.get("posture") or {}).get("cost", 9.0))
                    if e < 1.0 and sl >= g("FT_ASLK", 3.0):
                        rows.append((pc + 0.05 * max(0.0, 8.0 - sl), goal, dy, dz, pl, sl, pc))
            if len([r_ for r_ in rows if r_[0] < 0.4]) >= 3:
                break
        rows.sort(key=lambda r_: r_[0])
        if not rows:
            rows = [(0, Pose(P0 + np.array([0.0, g("FT_ADY", 0.06), g("FT_ADZ", 0.04)]), _rx(-g("FT_APL", 15.0)) @ R0), 0, 0, 0, 0, 0)]
        # the path: RRT-Connect around the table edge is random and failed live once (y3: path cut the table 28.6 mm): retry
        # seeds, then the next goal; fall back to the plan of the largest min clearance
        fall = None
        for row in rows[:4]:
            for sd in range(int(g("FT_ASEEDS", 4))):
                r = _ap_seeded(arm, cc, "L", [row[1]], hand_q=hq, trunk="fixed", posture="adl", idle=None, seed=sd, q_base=qb)
                mc = float(r.report.get("min_clearance_mm") or -1e9)
                print(f"FT L park goal dy {row[2]} dz {row[3]} pitch {row[4]} slack {row[5]} cost {row[6]:.2f} seed {sd}: ok {r.ok} min clear {mc:.1f}", flush=True)
                if r.ok:
                    return r
                if fall is None or mc > fall[0]:
                    fall = (mc, r)
        return fall[1]

    def a_rrest(cc):
        from hoigenbench.skills.kin import TRUNK
        P0, R0 = _start_wrist(cc, "R")
        arm, hq = _init_q(cc, "R")
        an = list(cc.info["actuator_names"]); init = np.asarray(cc.info["init_targets"], float)
        tr0 = {n: float(init[an.index(n)]) for n in TRUNK}
        tb = cc.info["constants"]["table"]
        yedge = min(float(v[1]) for v in tb["polygon"])
        via = Pose(np.array([P0[0] + 0.04, yedge - g("FT_AVY", 0.12), float(tb["z_top"]) + g("FT_AVZ", 0.06)]), R0)
        goal = Pose(P0 + np.array([0.0, 0.0, g("FT_ARZ", 0.02)]), R0)
        if g("FT_ALCON", 0.0) > 0:   # the L lands WITH the trunk return (the idle re-solve flipped L branches inside one
            # knot, shoulder abd +11 deg in 0.12 s, L hand 0.9 m/s): plan R alone, then L joints = park -> start blended by the
            # trunk's return progress per knot (both hands come home as the body sits back); kept only if check_path is clear
            r = None
            for sd in range(int(g("FT_ARSEED", 0.0)), int(g("FT_ARSEED", 0.0)) + int(g("FT_ASEEDS", 4))):
                r_ = _ap_seeded(arm, cc, "R", [goal] if g("FT_AVIA", 1.0) <= 0 else [via, goal], hand_q=hq, trunk=tr0, posture="adl",
                                idle=None, q_nom=arm, seed=sd, via_blend_m=g("FT_AVB", 0.05))
                print(f"FT R rest (con) seed {sd}: ok {r_.ok} min clear {float(r_.report.get('min_clearance_mm') or -1e9):.1f}", flush=True)
                if r is None or r_.ok:
                    r = r_
                if r_.ok:
                    break
            armL, hqL = _init_q(cc, "L")
            tg_ = np.asarray(cc.cmd.targets, float)
            qLp = {n: float(tg_[an.index(n)]) for n in list(armL) + list(hqL)}
            fl0 = sum(float(tg_[an.index(n)]) for n in TRUNK if n.endswith("flex"))
            fl1 = sum(tr0[n] for n in TRUNK if n.endswith("flex"))
            ks = []
            for kq in r.knots:
                fl = sum(float(kq.get(n, tg_[an.index(n)])) for n in TRUNK if n.endswith("flex"))
                u = min(1.0, max(0.0, (fl - fl0) / (fl1 - fl0))) if abs(fl1 - fl0) > 1e-3 else 1.0
                u = u * u * (3 - 2 * u) if g("FT_ALSM", 1.0) > 0 else u
                ks.append(dict(kq, **{n: qLp[n] + u * (v - qLp[n]) for n, v in dict(armL, **hqL).items()}))
            ks[-1].update(dict(armL, **hqL))
            chk = AP.check_path(cc, "L", [{n: v for n, v in k_.items() if not n.startswith("R_")} for k_ in ks], max(r.T, 1.0), hand_q=hqL)
            print(f"FT L land (con) check: min clear {chk['min_clearance_mm']} mm, viol {chk['violations'][:2]}, hand peak {chk['hand_peak_mps']}", flush=True)
            if chk["min_clearance_mm"] >= g("FT_ALCMIN", -2.0):
                r.knots[:] = ks
                S["L_con"] = True
                return r
            print("FT L land (con) rejected: R rest with the idle L re-solve", flush=True)
        if g("FT_AVIA", 1.0) > 0:
            return _ap_seeded(arm, cc, "R", [via, goal], hand_q=hq, trunk=tr0, posture="adl", idle="auto", q_nom=arm,
                              via_blend_m=g("FT_AVB", 0.05))
        # FT_AVIA 0 (plan time at 59.7 s: feasible, 1 speed peak, out to the side and down): no via, RRT seeds retried
        fall = None
        for sd in range(int(g("FT_ASEEDS", 4))):
            r = _ap_seeded(arm, cc, "R", [goal], hand_q=hq, trunk=tr0, posture="adl", idle="auto", q_nom=arm, seed=sd)
            mc = float(r.report.get("min_clearance_mm") or -1e9)
            print(f"FT R rest seed {sd}: ok {r.ok} min clear {mc:.1f}", flush=True)
            if r.ok:
                return r
            if fall is None or mc > fall[0]:
                fall = (mc, r)
        return fall[1]

    def a_land(cc, side):
        arm, hq = _init_q(cc, side)
        return [dict(arm, **hq)]

    # ---------------- L chain ----------------
    def l_lift(cc):
        p, R = wrist_now(cc, "L")
        return chain(cc, "L", [Pose(p + np.array([0, g("FT_LUY", 0.01), g("FT_LUP", 0.08)]), R)], qLo, koL, tag="L_lift")

    def l_pre(cc):
        pn, Rn = note(cc)
        P = place(GL, pn, Rn)
        d = Rn @ dinL
        n = Rn[:, 2]
        Wp, WR = wrist_now(cc, "L")
        v1 = np.asarray(P.p) - 0.06 * d + np.array([0, -0.03, 0.05])
        return chain(cc, "L", [Pose(0.5 * (Wp + v1) + np.array([0, 0, 0.02]), slerp(WR, np.asarray(P.R), 0.5)), Pose(v1, P.R),
                               Pose(np.asarray(P.p) - 0.04 * d, P.R),
                               Pose(np.asarray(P.p) - 0.015 * d, P.R)], qLo, koL, tag="L_pre")

    def l_in(cc):
        pn, Rn = note(cc)
        P = place(GL, pn, Rn)
        n = Rn[:, 2]
        d = Rn @ dinL
        qs = chain(cc, "L", [Pose(np.asarray(P.p) - 0.005 * d, P.R), Pose(np.asarray(P.p), P.R)], qLo, koL, tag="L_in")
        k = cc.kin
        k.set_commanded(dict(qs[-1], **qLs)); k._fk()
        rows = []
        for f in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
            for i in (1, 2, 3, 4):
                try:
                    p = Rn.T @ (np.asarray(k.body_pose(f"LeftHand{f}{i}").p) - pn)
                except Exception:
                    continue
                rows.append(f"{f[:2]}{i}:{np.round(1e3 * p, 0).astype(int).tolist()}")
        k.sync(cc.obs["mj_qpos"])
        print("FT Lpinch links note-local mm", " ".join(rows), flush=True)
        return qs

    SEED_T = {kk: math.radians(v) for kk, v in (("Spine1_flex", 26.5), ("Spine2_flex", 4.2), ("Spine2_rot", 1.1), ("Chest_flex", 1.6), ("Chest_rot", 4.5))}

    def best_solve(cc, P, seeds):
        """R thumb-front pulp with the trunk free, from several trunk seeds (the reach is marginal: the solve depends on the
        seed; an official run got 10.6 / 29.5 mm from the current command where the dev run got 0.7 / 1.3 mm)."""
        best = None
        # a resumed run starts its command at info["init_targets"] (R arm at rest), a continuous run at the R hook
        # posture, and the marginal R reach converged to 0.5 vs 16.7 mm from those. Add the rest-arm seeds explicitly.
        tg0 = dict(zip(cc.kin.actuator_names, np.asarray(cc.info["init_targets"], float)))
        IA = {kk: v for kk, v in tg0.items() if kk.startswith("R_")}
        IT = {kk: v for kk, v in tg0.items() if kk.startswith(("Spine", "Chest"))}
        seeds = list(seeds) + [dict(IA, **IT), dict(IA, **SEED_T)]
        rows = []
        cmd0 = np.asarray(cc.cmd.targets, float).copy()
        bases = [("cmd", cmd0)] + ([("init", np.asarray(cc.info["init_targets"], float).copy())] if g("FT_BINIT", 0.0) > 0 else [])
        if g("FT_BINIT", 0.0) > 1:      # diagnostic: init targets with the current trunk / R arm commands
            b2 = np.asarray(cc.info["init_targets"], float).copy()
            for i_, nm_ in enumerate(cc.kin.actuator_names):
                if nm_.startswith(("R_", "Spine", "Chest")):
                    b2[i_] = cmd0[i_]
            bases.append(("init+cmdRT", b2))
        try:
            for bn, bv in bases:
                cc.cmd.targets[:] = bv
                for sd in seeds:
                    for rs in (True, False):
                        s_ = FH.solve(cc, "R", P, qRo, koR(cc), seed=dict(sd) if sd else None, restarts=rs, trunk=True, trunk_limit_deg=TL, iters=200)
                        rows.append((bn, round(1e3 * float(s_.pos_err_m), 1)))
                        if best is None or s_.pos_err_m < best.pos_err_m:
                            best = s_
        finally:
            cc.cmd.targets[:] = cmd0
        cc.kin.sync(cc.obs["mj_qpos"])
        print("FT best_solve errs", rows, flush=True)
        return best

    def get_qT(cc):
        try:
            return _get_qT(cc)
        except Exception:
            import traceback; traceback.print_exc(); sys.stdout.flush(); raise

    def _get_qT(cc):
        """trunk posture for the hand-over: R's thumb-front pulp at H needs the trunk (q2: 0.7 mm with, 41+ mm without)."""
        nonlocal GR, H
        if "qT" not in S and g("FT_PAIR", 1.0) > 0:
            return _pair_qT(cc)
        if "qT" not in S:
            # the R grasp point along the note's near edge is chosen at plan time (the continuous run's reach at
            # FT_PX 0.015 stays 10-17 mm short for every seed / command base; an earlier dev tail used 0.028)
            pxs = [float(x) for x in E("FT_PXS", "0.0").split(",") if x]
            best_ = None
            for px in pxs:
                GRc = (np.array([px, -0.038 + g("FT_PIN", 0.006), 0.0]) - GR[1] @ cR, GR[1])
                sc = best_solve(cc, place(GRc, *H), [None, SEED_T])
                print(f"FT px {px:.3f}: {1e3 * sc.pos_err_m:.1f} mm", flush=True)
                if best_ is None or sc.pos_err_m < best_[0].pos_err_m - 0.0005:
                    best_ = (sc, GRc, px)
            sR, GR, S["px"] = best_
            k = cc.kin; k.sync(cc.obs["mj_qpos"]); k.set_commanded(cc.cmd.targets)
            tg = dict(zip(k.actuator_names, np.asarray(cc.cmd.targets, float)))
            qT = {kk: float(sR.targets.get(kk, tg[kk])) for kk in tg if kk.startswith(("Spine", "Chest"))}
            if g("FT_LFIRST", 1.0) > 0:
                # L first (its MEASURED grasp, trunk free), then R arm-only on that trunk: with the plan's
                # scapulohumeral rhythm on, R's trunk-free choice left L 10-20 mm short (probe p14/p15, official-path
                # snapshot 47.0 s: H tilt 20 heading 15 z 0.86 -> L 4.0 mm, R 0.2 mm)
                pn, Rn = note(cc)
                Wp, WR = wrist_now(cc, "L")
                GLh = (Rn.T @ (Wp - pn), Rn.T @ WR)
                sL = FH.solve(cc, "L", place(GLh, *H), qLs, koL(cc), seed=None, restarts=True, trunk=True, trunk_limit_deg=TL, iters=200)
                qTL = {kk: float(sL.targets.get(kk, tg[kk])) for kk in tg if kk.startswith(("Spine", "Chest"))}
                sR2 = FH.solve(cc, "R", place(GR, *H), qRo, koR(cc), seed=dict(qTL), restarts=True, iters=200)
                k.sync(cc.obs["mj_qpos"])
                print(f"FT Lfirst L {1e3 * sL.pos_err_m:.1f} R@qTL {1e3 * sR2.pos_err_m:.1f} (Rfree {1e3 * sR.pos_err_m:.1f}) mm", flush=True)
                if g("FT_LFORCE", 0.0) > 0 or max(sL.pos_err_m, sR2.pos_err_m) < sR.pos_err_m + 0.002:
                    sR, qT = sR2, qTL
            q0 = {kk: float(tg.get(kk, v)) for kk, v in qT.items()}
            S["qT"], S["qT0"] = qT, q0
            S["qR_H"] = dict(FH.arm_q(sR, "R", qRo), **qT)
            print(f"FT qT err {1e3 * sR.pos_err_m:.1f} mm", {kk: round(math.degrees(v), 1) for kk, v in qT.items()},
                  "from", {kk: round(math.degrees(v), 1) for kk, v in q0.items()}, flush=True)
        return S["qT"], S["qT0"]

    def _pair_qT(cc):
        """Hand-over posture (closed two-arm chain on armplan's model, searched once on the official path and frozen:
        PAIR_*). The trunk start (qT0) is the commanded trunk now; R's grasp approach is planned from the MEASURED note pose."""
        nonlocal GR, H
        from hoigenbench.skills.kin import TRUNK
        H, GR = (PAIR_H[0].copy(), PAIR_H[1].copy()), (PAIR_GR[0].copy(), PAIR_GR[1].copy())
        tg = dict(zip(cc.kin.actuator_names, np.asarray(cc.cmd.targets, float)))
        S["qT"], S["qT0"] = dict(PAIR_TRUNK), {n: float(tg[n]) for n in TRUNK}
        S["qL_H"] = dict(PAIR_QL, **PAIR_TRUNK)
        S["qR_H"] = dict(PAIR_QR, **PAIR_TRUNK)
        cc.kin.sync(cc.obs["mj_qpos"])
        return S["qT"], S["qT0"]

    def l_carry(cc):
        pn, Rn = note(cc)
        Wp, WR = wrist_now(cc, "L")
        G = (Rn.T @ (Wp - pn), Rn.T @ WR)
        S["GLm"] = G
        qT, q0 = get_qT(cc)
        out_ = []
        fs = (0.35, 0.7, 1.0)
        if g("FT_PAIR", 1.0) > 0:      # the earlier note path (peels the strip: up + toward H) for the first knots, pair posture last
            fs = tuple(float(v) for v in E("FT_PLF", "0.15,0.35,0.7").split(","))
        for f in fs:
            p = pn + f * (H[0] - pn) + np.array([0, 0, 0.02 * math.sin(math.pi * f)])
            Rf = slerp(Rn, H[1], f)
            sd = {kk: q0[kk] + f * (qT[kk] - q0[kk]) for kk in qT}
            s_ = FH.solve(cc, "L", place(G, p, Rf), qLs, koL(cc), seed=sd, iters=80)
            q_ = FH.arm_q(s_, "L", qLs); q_.update(sd)
            out_.append((q_, s_))
        cc.kin.sync(cc.obs["mj_qpos"])
        print("FT L_carry errs", [round(1e3 * float(x[1].pos_err_m), 1) for x in out_], flush=True)
        if g("FT_PAIR", 1.0) > 0:
            return [x[0] for x in out_] + [dict(S["qL_H"])]
        return [x[0] for x in out_]

    def l_out(cc):
        pn, Rn = note(cc)
        Wp, WR = wrist_now(cc, "L")
        d = Rn @ dinL
        n = Rn[:, 2]
        o2 = np.array([float(v) for v in E("FT_LOUT2", "0,-0.02,-0.03").split(",")])   # second knot offset (toward the body flexed L elbow to 138)
        return chain(cc, "L", [Pose(Wp - 0.03 * d, WR), Pose(Wp - 0.05 * d + o2, WR)], qLo, koL, tag="L_out")

    L0 = after_L
    def add(lane, name, sk, after):
        out.append(Step(name, sk, lane=lane, after=after) if after else Step(name, sk, lane=lane))
        return name

    if E("FT_SKIPL"):   # DEV ONLY: resumed from a snapshot where L already holds the note
        nm = add("L", "T_Lclose", FK.LazyHandTo("L", lambda cc: _geo(cc) or qLs, T=0.1, efforts=EFF("L"), name="T_Lclose"), L0)
    else:
        nm = add("L", "T_geo", Flag(lambda cc: _geo(cc)), L0)
        nm = add("L", "T_Llift", FH.JointPath("L", l_lift, T=0.7, name="T_Llift", stiff={"L_arm": 1.0}), nm)
        nm = add("L", "T_Lpre", FH.JointPath("L", l_pre, T=g("FT_LPT", 1.8), name="T_Lpre"), nm)
        nm = add("L", "T_Lin", FH.JointPath("L", l_in, T=0.6, name="T_Lin", hold_s=0.1), nm)
        nm = add("L", "T_Lclose", FK.LazyHandTo("L", lambda cc: qLs, T=0.4, efforts=EFF("L"), name="T_Lclose"), nm)
    nm = add("L", "T_Lflag", Flag(lambda cc: S.update(L_grip=True, t_lgrip=cc.t)), nm)
    nm = add("L", "T_Lwait", Hold("L", lambda cc: S.get("R_out_done", False), name="T_Lwait"), nm)
    nm = add("L", "T_Lcarry", FH.JointPath("L", l_carry, T=g("FT_LCT", 1.8), efforts=EFF("L"), name="T_Lcarry", hold_s=0.1), nm)
    nm = add("L", "T_Lflag2", Flag(lambda cc: S.update(L_at_ho=True)), nm)
    # 1.5 s (was 0.9): the re-solved pair moves the trunk ~12 deg flex here (0.9 s gave 46.8 deg/s)
    nm = add("L", "T_Lcomp", FH.JointPath("L", lambda cc: l_comp(cc), T=g("FT_RIT", 1.5), efforts=EFF("L"), name="T_Lcomp"), nm)
    nm = add("L", "T_Lwait2", Hold("L", lambda cc: S.get("R_grip", False), name="T_Lwait2"), nm)
    nm = add("L", "T_Lopen", FK.LazyHandTo("L", lambda cc: qLo, T=0.3, name="T_Lopen"), nm)
    if g("FT_RW2", 0.0) > 0:
        nm = add("L", "T_Lgo", Flag(lambda cc: S.update(t_lout_go=cc.t)), nm)
    nm = add("L", "T_Lout", FH.JointPath("L", l_out, T=0.8, name="T_Lout"), nm)
    nm = add("L", "T_Lflag3", Flag(lambda cc: S.update(L_out=True)), nm)
    if g("FT_LREST", 1.0) > 0 and g("FT_AREST", 0.0) > 0:
        if g("FT_ALQB", 0.0) > 0:
            nm = add("L", "T_Lwdt", Hold("L", lambda cc: "door_trunk" in S, name="T_Lwdt"), nm)
        nm = add("L", "T_Lrest", APath("L", a_lpark, g("FT_ALT", 1.8), g("FT_ALS", 1.5), name="T_Lrest"), nm)
        nm = add("L", "T_Lpark", Hold("L", lambda cc: S.get("R_rest_done", False), name="T_Lpark", timeout_s=40.0), nm)
        add("L", "T_Lland", FH.JointPath("L", lambda cc: a_land(cc, "L"), T=g("FT_ALLT", 1.6), name="T_Lland"), nm)
    elif g("FT_LREST", 1.0) > 0:
        if g("FT_REST3", 2.0) >= 2:
            nm = add("L", "T_Lrest", FH.JointPath("L", lambda cc: rest2_knots(cc, "L"), T=g("FT_LRT", 1.8), name="T_Lrest"), nm)
            nm = add("L", "T_Lpark", Hold("L", lambda cc: S.get("R_rest_go", False), name="T_Lpark"), nm)
            add("L", "T_Lland", FH.JointPath("L", lambda cc: rest2_knots(cc, "L", land_only=True), T=g("FT_LLT", 2.4), name="T_Lland"), nm)
        else:
            add("L", "T_Lrest", FH.JointPath("L", lambda cc: rest_knots(cc, "L"), T=g("FT_LRT", 2.6), name="T_Lrest"), nm)
    else:
        nm = add("L", "T_Lrelax", FH.HandTo("L", FK_POINT("L"), T=0.4, name="T_Lrelax"), nm)
        add("L", "T_Lhome", JH.JointHome("L", T=1.6, retreat=None, scene=("pen", "pad", "note")), nm)

    # ---------------- R chain ----------------
    def r_out(cc):
        Wp, WR = wrist_now(cc, "R")
        fw = S.get("fw", np.array([-0.64, 0.77, 0.0]))
        return chain(cc, "R", [Pose(Wp + np.array([0, 0, -0.015]) - 0.01 * fw, WR), Pose(Wp + np.array([0.02, -0.04, -0.02]) - 0.03 * fw, WR)],
                     S.get("hq_hook") or qRo, koR, tag="R_out")

    def r_pre(cc):
        if g("FT_PAIR", 1.0) > 0:
            return _r_pair(cc, pre=True)
        P = place(GR, *H)
        d = H[1] @ aRn
        n = H[1][:, 2]
        qT, _ = get_qT(cc)
        q_in = S["qR_H"]
        S["q_rin"] = q_in
        s1 = FH.solve(cc, "R", Pose(np.asarray(P.p) - 0.04 * d - 0.03 * n, P.R), qRo, koR(cc), seed=q_in, iters=200)
        if s1.pos_err_m > 0.005:
            s1 = FH.solve(cc, "R", Pose(np.asarray(P.p) - 0.04 * d - 0.03 * n, P.R), qRo, koR(cc), seed=q_in, restarts=True)
        cc.kin.sync(cc.obs["mj_qpos"])
        print(f"FT R_pre err {1e3 * s1.pos_err_m:.1f}", flush=True)
        return [dict(FH.arm_q(s1, "R", qRo), **qT)]

    def get_qT2(cc):
        """at the hand-over: R thumb-front pulp at the ACTUAL note pose with the trunk free (q4b: 1.7 mm; trunk held: 26+ mm);
        the L arm re-solved under that trunk to keep its commanded wrist pose (the note stays put while the trunk moves)."""
        if "qT2" in S:
            return S["qT2"]
        pn, Rn = note(cc)
        P = place(GR, pn, Rn)
        d = Rn @ aRn
        sR = None
        if g("FT_Q2FIX", 1.0) > 0:     # R arm-only on the hand-over trunk first (a free trunk moves L's note)
            sR = FH.solve(cc, "R", P, qRo, koR(cc), seed=dict(S.get("qR_H") or {}), restarts=True, iters=200)
            cc.kin.sync(cc.obs["mj_qpos"])
            print(f"FT qT2 fixed-trunk R {1e3 * sR.pos_err_m:.1f} mm", flush=True)
        if sR is None or sR.pos_err_m > 0.002:
            sF = best_solve(cc, P, [S.get("qR_H"), S["qT"], SEED_T])
            if sR is None or sF.pos_err_m < sR.pos_err_m - 0.001:
                sR = sF
        tg = dict(zip(cc.kin.actuator_names, np.asarray(cc.cmd.targets, float)))
        qT2 = {kk: float(sR.targets.get(kk, tg[kk])) for kk in tg if kk.startswith(("Spine", "Chest"))}
        qin = dict(FH.arm_q(sR, "R", qRo), **qT2)
        sP = FH.solve(cc, "R", Pose(np.asarray(P.p) - 0.015 * d, P.R), qRo, koR(cc), seed=qin, iters=150)
        qpre = dict(FH.arm_q(sP, "R", qRo), **qT2) if sP.pos_err_m < 0.004 else None
        k = cc.kin
        k.sync(cc.obs["mj_qpos"]); k.set_commanded(cc.cmd.targets); k._fk()
        WL = k.wrist("L"); WL = Pose(np.asarray(WL.p, float).copy(), np.asarray(WL.R, float).copy())
        sL = FH.solve(cc, "L", WL, qLs, koL(cc), seed=dict(qT2), iters=150)
        qL = dict(FH.arm_q(sL, "L", qLs), **qT2)
        k.sync(cc.obs["mj_qpos"])
        S["qT2"] = (qpre, qin, qL)
        print(f"FT qT2 R in {1e3 * sR.pos_err_m:.1f} pre {1e3 * sP.pos_err_m:.1f} L keep {1e3 * sL.pos_err_m:.1f} mm",
              {kk: round(math.degrees(v), 1) for kk, v in qT2.items() if abs(v) > 0.01}, flush=True)
        return S["qT2"]

    def _r_pair(cc, pre):
        """R to the pair grasp: armplan plan_path with the pair trunk, L at its pair posture as the obstacle."""
        qT, _ = get_qT(cc)
        an = cc.kin.actuator_names
        base = np.asarray(cc.cmd.targets, float).copy()
        for n, v in S["qL_H"].items():
            base[an.index(n)] = v
        if pre:
            P = place(GR, *H)
            d = H[1] @ aRn; n_ = H[1][:, 2]
            goals = [Pose(np.asarray(P.p) - 0.04 * d - 0.03 * n_, P.R)]
        else:
            pn, Rn = note(cc)
            P = place(GR, pn, Rn)
            d = Rn @ aRn
            goals = [Pose(np.asarray(P.p) - 0.015 * d, P.R), P]
        # every armplan option spelled out (the values are armplan's defaults on 2026-12-02 unless noted)
        res = AP.plan_path(cc, "R", goals, hand_q=qRo, held=None, allow=("note",), ignore=(), keepouts="auto", margin=None,
                           trunk=dict(qT), trunk_limit={"flex": 30, "reason": "pair trunk"}, natural=None, w_post=None,
                           q_nom=None, T=None, v_peak=0.9, trunk_rate_dps=40.0, joint_rate_dps=220.0, knot_m=0.07,
                           tol_mm=AP.TOL_MM, tol_deg=AP.TOL_DEG, q_start=None, q_base=base, held_other=True, rrt=True,
                           arc=True, seed=0, why=True, line_w=220.0, via_blend_m=0.0, **({"posture": "adl"} if g("FT_RPPOST", 0.0) > 0 else {}),
                           limit_margin_deg=(g("FT_RPLMD", 10.0) if pre else g("FT_RLMD", 3.0)), idle=None, idle_lift_m=0.012, carry_with=False, verbose=False)
        print(f"FT R_pair pre={pre} ok {res.ok} " + AP.table(res.report).replace(chr(10), " | ")[:600], flush=True)
        kn = [dict(k_) for k_ in res.knots]
        if pre and g("FT_RPTR", 0.0) > 0 and kn:   # trunk 0.6 -> 76 deg/s at 49.07 s (trunk_rate): armplan's knots sit on the pair
            tg = dict(zip(an, np.asarray(cc.cmd.targets, float)))   # trunk from the first knot; spread the trunk move over all knots
            for i, k_ in enumerate(kn):
                f = (i + 1) / len(kn)
                for j in list(k_):
                    if j.startswith(("Spine", "Chest")) and j in tg:
                        k_[j] = tg[j] + f * (k_[j] - tg[j])
            print("FT R_pair pre trunk spread over", len(kn), "knots", [sorted(k_)[:2] for k_ in kn[:1]], flush=True)
        return kn

    def get_resolve(cc):
        """The carry's first knots peel the strip and the note turns ~13 deg / 30 mm in L's pinch (measured), so the
        frozen pair no longer closes: R reached the note 4.5 deg from its supination stop. Re-solve the closed chain ONCE
        here with the MEASURED L grasp (a value that depends on the measured state), seeded at the frozen pair, the limit box
        rebased to it (FT_RSLMD deg off every stop), two H seeds (frozen, measured note)."""
        if "rs" in S:
            return S["rs"]
        from hoigenbench.skills.kin import TRUNK
        pn, Rn = note(cc)
        Wp, WR = wrist_now(cc, "L")
        GLm = (Rn.T @ (Wp - pn), Rn.T @ WR)
        x0 = np.array([PAIR_TRUNK[n] for n in TRUNK] + list(PAIR_QL.values()) + list(PAIR_QR.values()))
        box = (np.array([-0.12, -0.10, 0.78]), np.array([g("FT_HBX1", 0.08), g("FT_HBY1", 0.10), 0.98]))
        P = PS.Pair(cc, GLm, PAIR_GR, qLs, qRo, tl={"flex": 22.0, "rot": 14.0, "lat": 5.0}, lmd=g("FT_RSLMD", 10.0), box=box,
                    base=dict(PAIR_TRUNK, **PAIR_QL, **PAIR_QR), **({"jbox": JBOX} if g("FT_RSJB", 0.0) == 1 else
                                                                      {"jbox": JBOX2} if g("FT_RSJB", 0.0) == 2 else {}))
        best = None
        for hn, H0 in (("frozen", PAIR_H), ("meas", (pn, Rn))):
            x, Hs, _c = P.solve(x0, H0, iters=100)
            rp = P.report(x, Hs)
            sc = max(rp["L"]["err"], rp["R"]["err"]) + 10 * max(rp["L"]["rot"], rp["R"]["rot"])
            print(f"FT RESOLVE H0 {hn} score {sc:.2f} " + __import__("json").dumps(rp), flush=True)
            if best is None or sc < best[0]:
                best = (sc, x, Hs)
        _sc, x, Hs = best
        nt = len(TRUNK)
        qT2 = {n: float(v) for n, v in zip(TRUNK, x[:nt])}
        S["rs"] = (qT2, dict(zip(P.ML.arm, map(float, x[nt:nt + 9])), **qT2), dict(zip(P.MR.arm, map(float, x[nt + 9:nt + 18])), **qT2), Hs)
        cc.kin.sync(cc.obs["mj_qpos"])
        return S["rs"]

    def _r_in_rs(cc):
        """R in to the re-solved pair: a pre posture 15 mm back along the approach (IK seeded at the pair posture, its
        trunk), then the pair posture itself (joint space; L moves to its re-solved posture in the same 0.9 s)."""
        qT2, qL2, qR2, H2 = get_resolve(cc)
        P = place(GR, *H2)
        d = H2[1] @ aRn
        s1 = FH.solve(cc, "R", Pose(np.asarray(P.p) - g("FT_RSPRE", 0.015) * d, P.R), qRo, koR(cc), seed=dict(qR2), iters=150)
        cc.kin.sync(cc.obs["mj_qpos"])
        q1 = dict(FH.arm_q(s1, "R", qRo), **qT2)
        print(f"FT R_in_rs pre err {1e3 * s1.pos_err_m:.1f} mm", {k_: round(math.degrees(v), 1) for k_, v in q1.items() if "forearm" in k_ or "wrist" in k_}, flush=True)
        return [q1, dict(qR2, **qRo)] if s1.pos_err_m < 0.004 else [dict(qR2, **qRo)]

    def r_in(cc):
        if g("FT_RESOLVE", 1.0) > 0:
            return _r_in_rs(cc)
        if g("FT_PAIR", 1.0) > 0:
            return _r_pair(cc, pre=False)
        qpre, qin, _ = get_qT2(cc)
        return [qpre, qin] if qpre else [qin]

    def r_fix(cc):
        """The pair re-solve closes only to 1.8-3.8 mm (jbox) and the 0.45 g note slips out of a pinch that misses by ~2 mm
        (c2: R closed on air, note dropped when L opened): after R_in, one arm-only IK of the R grasp on the MEASURED note."""
        pn, Rn = note(cc)
        Wp, WR = wrist_now(cc, "R")
        P = place(GR, pn, Rn)
        s_ = FH.solve(cc, "R", P, qRo, koR(cc), iters=150)
        q_ = FH.arm_q(s_, "R", qRo)
        print(f"FT R_fix wrist off {1e3 * float(np.linalg.norm(np.asarray(P.p) - Wp)):.1f} mm, IK err {1e3 * s_.pos_err_m:.1f} mm, posture "
              f"{PO.posture_cost(q_, cc, 'R'):.2f} {PO.flags_of(PO.posture_terms(q_, cc, 'R'))[:3]}", flush=True)
        cc.kin.sync(cc.obs["mj_qpos"])
        return [q_]

    def l_comp(cc):
        if g("FT_RESOLVE", 1.0) > 0:  # L to the re-solved pair posture (measured grasp)
            return [dict(get_resolve(cc)[1])]
        if g("FT_PAIR", 1.0) > 0:     # L holds its pair posture
            return [dict(S["qL_H"])]
        return [get_qT2(cc)[2]]

    def door_nat(cc, G):
        """The note's lean and in-plane turn on the door are free (E6: normal within 15 deg, centre on the face): choose
        them by the R stick pose's posture (posture.py cost + reach), the note-in-hand grasp G as MEASURED. FT_DKEY pins one."""
        nonlocal Rd, st, CD
        yface = float(cc.info["constants"]["objects"]["door"]["regions"]["face"]["box_world"][0][1])
        key = E("FT_DKEY", "")
        cands = ([tuple(float(v) for v in key.split(","))] if key else
                 [(ln, ps_) for ln in [float(v) for v in E("FT_DLEANS", "30,40").split(",")]
                  for ps_ in [float(v) for v in E("FT_DPSIS", "-60,-45,-30,-15,0,15,30").split(",")]])
        rows = []
        for ln, ps_ in cands:
            Rd_ = door_R(ln, ps_)
            st_ = Rd_ @ np.array([0.0, 0.027, -0.0005])
            CD_ = np.array([g("FT_DX", 0.05), yface - st_[1], g("FT_DZ", 0.93)])
            sol = FH.solve(cc, "R", place(G, CD_ + np.array([0, g("FT_DOV", 0.032), 0]), Rd_), qRc, koD(cc), trunk=True, trunk_limit_deg=TL, restarts=True)
            q = FH.arm_q(sol, "R", qRc)
            pc = PO.posture_cost(q, cc, "R")
            e = 1e3 * sol.pos_err_m
            rows.append((pc + 2.0 * max(0.0, e - 1.5), (ln, ps_), e, pc, PO.flags_of(PO.posture_terms(q, cc, "R"))[:3], Rd_, st_, CD_))
            cc.kin.sync(cc.obs["mj_qpos"])
        rows.sort(key=lambda r: r[0])
        for r in rows[:6]:
            print(f"FT door nat {r[1]} score {r[0]:.2f} err {r[2]:.1f} cost {r[3]:.2f} {r[4]}", flush=True)
        Rd, st, CD = rows[0][5], rows[0][6], rows[0][7]

    def r_door(cc):
        pn, Rn = note(cc)
        Wp, WR = wrist_now(cc, "R")
        G = (Rn.T @ (Wp - pn), Rn.T @ WR)
        S["GRm"] = G
        if g("FT_DNAT", 0.0) > 0:
            door_nat(cc, G)
        pre = CD - np.array([0, g("FT_DPRE", 0.03), 0])
        out_ = []
        for f in (0.33, 0.67, 1.0):
            p = pn + f * (pre - pn) + np.array([0, 0, 0.03 * math.sin(math.pi * f)])
            out_.append(place(G, p, slerp(Rn, Rd, f)))
        if g("FT_DAP", 0.0) > 0:   # door knots by armplan's natural IK (posture "adl", one trunk lean for the door AND the stick
            # pose, the held note and the door allowed); plan time on x0 at 54.1: sup 52 / 47 / 51 / 50 vs the warm chain's 55 / 53 / 59 / 60
            Pst = place(G, CD + np.array([0, g("FT_DOV", 0.032), 0]), Rd)
            r = AP.plan_path(cc, "R", out_ + [Pst], hand_q=qRc, held="note", allow=("door",), trunk=E("FT_DAPT", "search"),
                             posture="adl", idle=None, goals_only=True)
            for i, q in enumerate(r.knots):
                gg = r.report["goals"][i]
                print(f"FT R_doorAP k{i} err {gg.get('err_mm', float('nan')):.1f} posture {PO.posture_cost(q, cc, 'R'):.2f} "
                      f"el {math.degrees(q.get('R_elbow_flex', float('nan'))):.1f} pr {math.degrees(q.get('R_forearm_pron', float('nan'))):.1f}", flush=True)
            cc.kin.sync(cc.obs["mj_qpos"])
            S["q_stick_ap"] = r.knots[-1]
            S["door_trunk"] = {n: float(v) for n, v in r.knots[-2].items() if n.split("_")[0] in ("Spine1", "Spine2", "Chest")}
            return r.knots[:-1]
        ks_ = chain(cc, "R", out_, qRc, koD, trunk=True, tag="R_door", comfort=(PO.COMFORT_ADL if g("FT_DCOMF", 0.0) > 0 else None))
        S["door_trunk"] = {n: float(v) for n, v in ks_[-1].items() if n.split("_")[0] in ("Spine1", "Spine2", "Chest")}
        return ks_

    def r_stick(cc):
        G = S["GRm"]
        if g("FT_GRM2", 1.0) > 0:   # re-measure the note in the hand at the stick start (it turns in the pulp pinch on the carry)
            pn, Rn = note(cc)
            Wp, WR = wrist_now(cc, "R")
            G = (Rn.T @ (Wp - pn), Rn.T @ WR)
        # 32 mm past the face (was 12: 0.2 N net): the strip sticks, then the pinch presses the note on 2.5-4.7 N net (C3;
        # 25 mm gave 1-3.4 N depending on the grasp, 40 mm 51 N hand-door)
        if g("FT_DAP", 0.0) == 1:   # the stick pose by the same natural IK, trunk fixed at the door's lean (FT_DAP 2: door only)
            r = AP.plan_path(cc, "R", [place(G, CD + np.array([0, g("FT_DOV", 0.032), 0]), Rd)], hand_q=qRc, held="note", allow=("door",),
                             trunk="fixed", posture="adl", idle=None, goals_only=True)
            q = r.knots[-1]
            print(f"FT R_stickAP err {r.report['goals'][0].get('err_mm', float('nan')):.1f} posture {PO.posture_cost(q, cc, 'R'):.2f} "
                  f"el {math.degrees(q.get('R_elbow_flex', float('nan'))):.1f} pr {math.degrees(q.get('R_forearm_pron', float('nan'))):.1f}", flush=True)
            cc.kin.sync(cc.obs["mj_qpos"])
            return [q]
        return chain(cc, "R", [place(G, CD + np.array([0, g("FT_DOV", 0.032), 0]), Rd)], qRc, koD, trunk=True, tag="R_stick", comfort=(PO.COMFORT_ADL if g("FT_DCOMF", 0.0) > 0 else None))

    def r_away(cc):
        Wp, WR = wrist_now(cc, "R")
        if g("FT_RAWY", 0.035) > 0:   # near-edge grasp (index behind the note's bottom edge): slide down along the note out of it, then back
            pn, Rn = note(cc)
            sy = unit(Rn[:, 1] - np.dot(Rn[:, 1], Rn[:, 2]) * Rn[:, 2])
            p1 = Wp - g("FT_RAWY", 0.035) * sy + np.array([0, -0.003, 0])
            if g("FT_RAWU", 0.0) > 0:   # the second (back-off) knot turns the forearm out by the angle of least posture cost
                # (x0: R_away k1 sup 70.5); the first knot (slide down along the note, which wipes it flat) is unchanged
                q0 = chain(cc, "R", [Pose(p1, WR)], qRo, koR, trunk=True, tag="R_away")[0]
                k = cc.kin; k.sync(cc.obs["mj_qpos"]); k._fk()
                ax = unit(np.asarray(k.d.xpos[k.m.body("RightHand").id]) - np.asarray(k.d.xpos[k.m.body("RightForeArm").id]))
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                rot = lambda d: np.eye(3) + math.sin(math.radians(d)) * K + (1 - math.cos(math.radians(d))) * K @ K
                rows = []
                for d in ([float(E("FT_RAWUD"))] if E("FT_RAWUD", "") else [x for x in (-40, -30, -20, -10, 0, 10, 20, 30, 40) if abs(x) <= g("FT_RAWU", 0.0)]):
                    s_ = FH.solve(cc, "R", Pose(p1 + np.array([0, -0.05, -0.02]), rot(d) @ WR), qRo, koR(cc), seed=q0, iters=100, trunk=True, trunk_limit_deg=TL)
                    q_ = FH.arm_q(s_, "R", qRo)
                    rows.append((PO.posture_cost(q_, cc, "R") + 2.0 * max(0.0, 1e3 * s_.pos_err_m - 1.5), d, q_, s_.pos_err_m))
                rows.sort(key=lambda r: r[0])
                c_, d, q_, e_ = rows[0]
                print(f"FT R_away unwind {d} deg cost {c_:.2f} err {1e3 * e_:.1f} mm pr {math.degrees(q_.get('R_forearm_pron', 0)):.1f}", flush=True)
                cc.kin.sync(cc.obs["mj_qpos"])
                return [q0, q_]
            return chain(cc, "R", [Pose(p1, WR), Pose(p1 + np.array([0, -0.05, -0.02]), WR)], qRo, koR, trunk=True, tag="R_away")
        if g("FT_RAWX", 0.0) > 0:   # right-edge grasp: slide the fingers out from behind the note to the right (+x note) first
            pn, Rn = note(cc)
            sx = unit(Rn[:, 0] - np.dot(Rn[:, 0], Rn[:, 2]) * Rn[:, 2])
            return chain(cc, "R", [Pose(Wp + g("FT_RAWX", 0.0) * sx, WR), Pose(Wp + g("FT_RAWX", 0.0) * sx + np.array([0, -0.05, -0.03]), WR)],
                         qRo, koR, trunk=True, tag="R_away")
        return chain(cc, "R", [Pose(Wp + np.array([0, -0.004, -0.02]), WR), Pose(Wp + np.array([0, -0.06, -0.04]), WR)], qRo, koR, trunk=True, tag="R_away")

    def r_press(cc):
        pn, Rn = note(cc)
        hq = FK_POINT("R")
        pt, f_loc, n_loc = pad_geo(cc, "R", hq)
        R0 = FH.frame(n_loc, np.array([0.0, 1.0, 0.0]), f_loc, unit([0.0, g("FT_PFY", 0.3), 1.0]))
        tgt = pn + Rn @ np.array([0.0, g("FT_PRY", 0.012), 0.0])
        S["press_tgt"] = tgt
        return chain(cc, "R", [Pose(tgt + np.array([0, -0.04, -0.01]) - R0 @ pt, R0), Pose(tgt + np.array([0, -0.002, 0]) - R0 @ pt, R0),
                               Pose(tgt + np.array([0, g("FT_PRD", 0.005), 0]) - R0 @ pt, R0)], hq, koR, trunk=True, tag="R_press")

    def r_pout(cc):
        Wp, WR = wrist_now(cc, "R")
        dz = -0.04 if g("FT_RRV2", 1.0) <= 0 else g("FT_POZ", 0.0)    # no descent onto the table (fingers hung on it at 57.25 s)
        if g("FT_POPR", 0.0) > 0:
            # the hand is off the note: turn the forearm out of the door supination (v2: sup 65-67 through away / pout) while
            # backing off: each knot's wrist turned about the forearm axis (elbow -> wrist) by the angle of least posture cost
            k = cc.kin; k.sync(cc.obs["mj_qpos"]); k._fk()
            ax = unit(np.asarray(k.d.xpos[k.m.body("RightHand").id]) - np.asarray(k.d.xpos[k.m.body("RightForeArm").id]))
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            rot = lambda d: np.eye(3) + math.sin(math.radians(d)) * K + (1 - math.cos(math.radians(d))) * K @ K
            hq = FK_POINT("R"); out = []; seed = None
            pins = [float(v) for v in E("FT_POPRD", "").split(",") if v]   # pinned dev choice per knot (e.g. 0,30)
            for ki, (pp, lim) in enumerate(((Wp + np.array([0, -0.03, -0.005]), g("FT_POPR0", 15.0)), (Wp + np.array([0, -0.08, dz]), g("FT_POPR", 0.0)))):
                rows = []
                for d in ([pins[ki]] if len(pins) == 2 else [x for x in (-40, -30, -20, -10, 0, 10, 20, 30, 40) if abs(x) <= lim]):
                    s_ = FH.solve(cc, "R", Pose(pp, rot(d) @ WR), hq, koR(cc), seed=seed, iters=100, trunk=True, trunk_limit_deg=TL)
                    q_ = FH.arm_q(s_, "R", hq)
                    rows.append((PO.posture_cost(q_, cc, "R") + 2.0 * max(0.0, 1e3 * s_.pos_err_m - 1.5), d, q_, s_.pos_err_m))
                rows.sort(key=lambda r: r[0])
                c_, d, q_, e_ = rows[0]; seed = q_; out.append(q_)
                print(f"FT R_pout unwind {d} deg cost {c_:.2f} err {1e3 * e_:.1f} mm pr {math.degrees(q_.get('R_forearm_pron', 0)):.1f}", flush=True)
            cc.kin.sync(cc.obs["mj_qpos"])
            return out
        return chain(cc, "R", [Pose(Wp + np.array([0, -0.03, -0.005]), WR), Pose(Wp + np.array([0, -0.08, dz]), WR)], FK_POINT("R"), koR, trunk=True, tag="R_pout")

    def stick_done(cc):
        if stuck(cc, "door") >= int(g("FT_NST", 6)):
            S.setdefault("t_stuck", cc.t)
        return "t_stuck" in S and cc.t >= S["t_stuck"] + g("FT_STD", 0.0)

    R0n = after_R
    nm = add("R", "T_Rhold", Hold("R", lambda cc: S.get("L_grip", False) and cc.t > S["t_lgrip"] + 0.15, name="T_Rhold"), R0n)
    nm = add("R", "T_Rout", FH.JointPath("R", r_out, T=0.7, name="T_Rout"), nm)
    nm = add("R", "T_Rflag", Flag(lambda cc: S.update(R_out_done=True)), nm)
    nm = add("R", "T_Rpre", FH.JointPath("R", r_pre, T=1.6, name="T_Rpre"), nm)
    nm = add("R", "T_Rwait", Hold("R", lambda cc: S.get("L_at_ho", False), name="T_Rwait"), nm)
    nm = add("R", "T_Rin", FH.JointPath("R", r_in, T=g("FT_RIT", 1.5), name="T_Rin", hold_s=0.1), nm)
    if g("FT_RFIX", 0.0) > 0:
        nm = add("R", "T_Rfix", FH.JointPath("R", r_fix, T=g("FT_RFT", 0.4), name="T_Rfix", hold_s=0.1), nm)
    nm = add("R", "T_Rclose", FK.LazyHandTo("R", lambda cc: qRc, T=0.4, efforts=EFF("R"), name="T_Rclose"), nm)
    nm = add("R", "T_Rflag2", Flag(lambda cc: S.update(R_grip=True)), nm)
    # FT_RW2 > 0: the R door starts FT_RW2 s after the L pull-out starts (its first knot is out of the note) instead of
    # after it ends: the R forearm then holds the hand-over supination ~0.4 s less
    nm = add("R", "T_Rwait2", Hold("R", lambda cc: S.get("L_out", False) or (g("FT_RW2", 0.0) > 0 and "t_lout_go" in S
                                                                          and cc.t >= S["t_lout_go"] + g("FT_RW2", 0.0)), name="T_Rwait2"), nm)
    nm = add("R", "T_Rdoor", FH.JointPath("R", r_door, T=g("FT_DT", 2.4), efforts=EFF("R"), name="T_Rdoor", hold_s=0.1), nm)
    nm = add("R", "T_Rstick", FH.JointPath("R", r_stick, T=0.9, efforts=EFF("R"), name="T_Rstick", hold_s=0.3,
                                           until=stick_done), nm)
    nm = add("R", "T_Ropen", FK.LazyHandTo("R", lambda cc: qRo, T=0.3, name="T_Ropen"), nm)
    nm = add("R", "T_Raway", FH.JointPath("R", r_away, T=0.8, name="T_Raway"), nm)
    if g("FT_PRESS", 0.0) > 0:   # press off (E6 timing); C3 from the stick push
        nm = add("R", "T_Rpress", FH.JointPath("R", r_press, T=1.3, name="T_Rpress", hold_s=g("FT_PRH", 0.6)), nm)
    nm = add("R", "T_Rpout", FH.JointPath("R", r_pout, T=0.8, name="T_Rpout"), nm)
    if g("FT_RREST", 1.0) > 0 and g("FT_AREST", 0.0) > 0:
        nm = add("R", "T_Rgo", Flag(lambda cc: S.update(R_rest_go=True)), nm)
        nm = add("R", "T_Rrest", APath("R", a_rrest, g("FT_ART", 2.4), g("FT_ARS", 1.2), name="T_Rrest"), nm)
        nm = add("R", "T_Rdone", Flag(lambda cc: S.update(R_rest_done=True)), nm)
        add("R", "T_Rland", FH.JointPath("R", lambda cc: a_land(cc, "R"), T=g("FT_ARLT", 1.4), name="T_Rland"), nm)
    elif g("FT_RREST", 1.0) > 0:
        if g("FT_REST3", 2.0) >= 2:
            nm = add("R", "T_Rgo", Flag(lambda cc: S.update(R_rest_go=True)), nm)
            add("R", "T_Rrest", FH.JointPath("R", lambda cc: rest2_knots(cc, "R"), T=g("FT_RRT", 3.0), name="T_Rrest"), nm)
        else:
            add("R", "T_Rrest", FH.JointPath("R", lambda cc: rest_knots(cc, "R"), T=g("FT_RRT", 2.6), name="T_Rrest"), nm)
    else:
        add("R", "T_Rhome", JH.JointHome("R", T=1.8, retreat=None, scene=("pen", "note", "pad")), nm)
    return out


def pad_geo(c, side, hq):
    """index pad centre, distal direction (Index3 -> pad), palm normal: wrist frame, posture hq."""
    from _lib import palmpress as PM
    _, n_loc, _ = PM.heel_local(c, side, hq)
    Sd = FH.SIDE_NAME[side]
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side); Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
    pad = WR.T @ (np.asarray(k.body_pose(f"{Sd}HandIndex4_pad").p) - Wp)
    f_loc = unit(pad - WR.T @ (np.asarray(k.body_pose(f"{Sd}HandIndex3").p) - Wp))
    k.sync(c.obs["mj_qpos"])
    return pad + 0.004 * np.asarray(n_loc), f_loc, np.asarray(n_loc)


def slerp(R0, R1, f):
    from scipy.spatial.transform import Rotation as Rot, Slerp
    r = Rot.from_matrix(np.stack([R0, R1]))
    return Slerp([0, 1], r)([f]).as_matrix()[0]


def FK_POINT(s):
    return {**{f"{s}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},
            f"{s}_index_mcp_flex": 0.05, f"{s}_index_curl": 0.05, f"{s}_index_mcp_abd": 0.0,
            **{f"{s}_thumb_{j}": v for j, v in zip(TH_N, (0.6, 0.6, 0.6, 0.3, 0.3))}}
