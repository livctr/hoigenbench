"""Reference plan: peel_banana (ADL-002), 2026-11-24.

Chain: the left hand takes the lying banana by its upper half in a side tip pinch (_lib/flatpick), lifts it and turns it
stem-up in front of the chest (the wrist turned about the grasp point, knots by IK); [next stages: see the stage code below].
Reads only info (constants), obs (object poses, contacts) and ctx.kin.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
# (2026-12-14): the dev config pinned (cylinder wrap + strip pinch + bimanual strip a); an env var still overrides
_PIN = {'PB_ALONG': '0.0', 'PB_ASPIN': '-135', 'PB_HC': '[-0.02,0.12,0.997]', 'PB_PPHI': '', 'PB_SOFFS': '(-0.013, 0.025, 0.010)', 'PB_STAGE': 'a2', 'PB_THUF': '103', 'PB_TILTP': '[0.0159,-0.0964,0.954]', 'PB_TILTQ': '[0.6095,-0.0868,-0.7832,0.0868]', 'PB_TSW': '4.5', 'PB_UEND': '103', 'PB_UPSI': '-15', 'PB_WDX': '-0.020', 'PB_WLH': '0.4', 'PB_WPM': '0.45', 'PT_BI': '1'}
for _k, _v in _PIN.items():
    os.environ.setdefault(_k, _v)

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # local stage modules

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import commanded  # noqa: E402

from _lib import finehand as FH  # noqa: E402
from _lib import flatpick as FK  # noqa: E402

BAN = "banana"
UP = np.array([0.0, 0.0, 1.0])


# the knob values the official configuration uses (incl. the c stage / tent), as plan defaults
BAKED = {"PB_ELC": "-15", "PB_PUSH": "1", "PB_PDN": "0.006", "PB_PPHI": "340", "PB_KAP_b": "0.6", "PB_A2_b": "100",
         "PB_TENTZ": "1", "PB_KAP_c": "0.25", "PB_CLDIR": "180", "PB_CREL_c": "40", "PB_CRELW": "0.025", "PB_A2_c": "90", "PB_ROTS_b": "15",
         # flesh flat pinned (near-tie 270 / 330 at 0.1 mm; 270 lays it fully on the plate), peel exit hardening
         "PB_FLATS": "270", "PB_TRETM": "0.08", "PB_O2ERR": "40", "PB_O2EL": "0,20,-15,45,70", "PB_O2SC": "away", "PB_LHSC": "1",
         "PB_TENTAT": '[0.18, 0.12]'}


def E(k, d):
    return os.environ.get(k, BAKED.get(k, d))       # DEV knobs (unset in the official run: BAKED or the default)


STAGE = E("PB_STAGE", "full")
ALONG = float(E("PB_ALONG", "0.035"))            # pick station toward the stem from the aabb centre (upper strips)
PICK_N = float(E("PB_PN", "9"))
HOLD_C = json.loads(E("PB_HC", "[0.02, 0.18, 0.93]"))   # the grasp point of the upright banana, world
UP_T = float(E("PB_UT", "2.2"))
EFF = lambda s: {f"{s}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}


def wrist_now(ctx, side):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets)
    k._fk()
    W = k.wrist(side)
    k.sync(ctx.obs["mj_qpos"])
    return W


def held_to(ctx, side, p_t, q_t, n=4, tag=""):
    """Wrist knots that carry the held banana (measured pose) to the world pose (p_t, q_t wxyz) as held. The turn is
    applied to the ACTUAL wrist and the present command-minus-actual offset (the arm's sag under load) is kept."""
    from scipy.spatial.transform import Rotation as _Rot
    p, R = bframe(ctx)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk(); Wa = k.wrist(side)
    Wc = wrist_now(ctx, side)
    Rt = _Rot.from_quat([q_t[1], q_t[2], q_t[3], q_t[0]]).as_matrix()
    rv = _Rot.from_matrix(Rt @ R.T).as_rotvec()
    ang = float(np.linalg.norm(rv)); axis = rv / max(ang, 1e-9)
    Wap, WaR, sag = np.asarray(Wa.p, float), np.asarray(Wa.R, float), np.asarray(Wc.p, float) - np.asarray(Wa.p, float)
    Rcor = np.asarray(Wc.R, float) @ WaR.T
    poses = []
    for i in range(1, n + 1):
        u = i / n
        Rd = FH.rot_about(axis, ang * u)
        pb = p + u * (np.asarray(p_t) - p)
        poses.append(Pose(pb + Rd @ (Wap - p) + sag, Rcor @ Rd @ WaR))
    print("PB held_to", tag, "turn_deg", round(math.degrees(ang), 1), "move_mm", round(1e3 * float(np.linalg.norm(np.asarray(p_t) - p)), 1),
          "sag_mm", round(1e3 * float(np.linalg.norm(sag)), 1), flush=True)
    return poses


def hand_cmd(ctx, side):
    return commanded(ctx, FH.hand_names(ctx.info, side))


def upright_knots(side, n=4):
    """Turn the held banana stem-up about its grasp point while carrying that point to HOLD_C (wrist knots by IK)."""
    def knots(ctx):
        try:
            return _knots(ctx)
        except Exception:
            import traceback
            traceback.print_exc(file=sys.stdout)
            raise

    def _knots(ctx):
        o = ctx.scene.obj(BAN)
        s = np.asarray(o.R, float)[:, 0]
        W = wrist_now(ctx, side)
        c = np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([ALONG + 0.002, 0.0, 0.0195])   # the grasp point on the axis
        ax = np.cross(s, UP)
        ang = math.atan2(np.linalg.norm(ax), float(s @ UP))
        ax = ax / max(np.linalg.norm(ax), 1e-9)
        ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
        hq = hand_cmd(ctx, side)
        tgt = np.asarray(HOLD_C, float)
        poses = []
        for i in range(1, n + 1):
            u = i / n
            Rr = FH.rot_about(ax, ang * u)
            Rr = FH.rot_about(UP, math.radians(float(E("PB_UPSI", "0"))) * u) @ Rr     # yaw about vertical
            poses.append(Pose(c + u * (tgt - c) + Rr @ (W.p - c), Rr @ W.R))
        ch = FH.chain(ctx, side, poses, [hq] * n, ko)
        errs = [round(1e3 * float(getattr(c_[1], "pos_err_true_m", c_[1].pos_err_m)), 1) for c_ in ch]
        print("PB upright ang_deg", round(math.degrees(ang), 1), "errs_mm", errs, flush=True)
        ctx.mark(skill="pb", event="upright_plan", errs=errs)
        return [c_[0] for c_ in ch]
    return knots


from _lib import squeeze as SQ  # noqa: E402

X_STEM = 0.088                               # the stem's middle along the banana's axis (x_t + cap + stem_len / 2)
X_RIM = float(E("PB_XRIM", "-0.030"))   # v5 (cup 65 mm; v4 -0.045): x_b + cup_len (was -0.070 on v3)                               # the cup rim = the lower hinges (x_b + cup_len)
Z_AX = 0.0195
R_HINGE = 0.018                              # hinge radius (a_mid)
HX = float(E("PB_HX", "-0.035"))             # the right hold's level along the axis (below the left pinch at ALONG)
RH_DEPTH = float(E("PB_RHD", "0.022"))
ST_DEPTH = float(E("PB_STD", "0.014"))
ST_DZ = float(E("PB_STZ", "0.0"))
ST_U = float(E("PB_STU", "0.0"))                # shift of the stem pinch along the pinch axis (toward the fingers: +)
HOLD_N = float(E("PB_HN", "15"))
SPSI = float(E("PB_SPSI", "0")) if E("PB_SPSI", "") else None    # stem pinch axis (deg about the banana axis from out_a)
SGAM = float(E("PB_SGAM", "270"))
SDEP = float(E("PB_SDEP", "0.0"))
SOUT = float(E("PB_SOUT", "0.0"))
TSEED = E("PB_TSEED", "1") == "1"   # the re-pinch's IK branch chosen by its swing   # stem pinch shifted along flap a's outward normal (m)
STEM_N = float(E("PB_SN", "8"))
B0 = math.radians(float(E("PB_B0", "-125")))  # the peeling hand's start pitch (tips below horizontal: negative)
KAP = float(E("PB_KAP", "0.0"))              # share of the strip's rotation the hand follows
TAB = E("PB_TAB", "1") == "1"                 # the two-phase pull: snap, let go, re-pinch the opened strip flat, swing it down
A_END = math.radians(float(E("PB_AEND", "50" if TAB else "110")))
PULL_T = float(E("PB_PT", "2.6"))


class Ents(tuple):
    """Peel entities for the force readers (a tuple of contact names) that still looks up as the scene object `banana`
    (inhand.measure / squeeze drift read the cup's pose): the strips are entities, not scene objects."""
    __hash__ = lambda self: hash(BAN)
    __eq__ = lambda self, o: o == BAN
    __str__ = lambda self: BAN


HOLD_ENTS = Ents(tuple(f"{BAN}_{k}" for k in ("bL", "bU", "cL", "cU")) + (BAN,))
STEM_ENT = Ents((f"{BAN}_aU",))


def bframe(ctx):
    o = ctx.scene.obj(BAN)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def bdir(R, deg):
    a = math.radians(deg)
    return R @ np.array([0.0, math.cos(a), math.sin(a)])


def bax(p, R, x):
    return p + R @ np.array([x, 0.0, Z_AX])


def err_mm(sol):
    return round(1e3 * float(getattr(sol, "pos_err_true_m", sol.pos_err_m)), 1)


def rhold_plan(ctx):
    """Right C pinch on the faces parallel to flap a's swing (thumb on b's 150 deg face, index + middle on c's 330 deg
    face), the palm on the side away from flap a: the stem's strip stays free down to the cup rim."""
    bb = ctx.blackboard
    if "rhold" in bb:
        return bb["rhold"]
    p, R = bframe(ctx)
    sh = FK.TipShape.of(ctx, "R", 0.039, 20.0)
    u_w, d_w = bdir(R, 330.0), bdir(R, 60.0)
    c = bax(p, R, HX)
    Rw = FH.frame(sh.u, u_w, sh.d, d_w)
    # the shape's contact point is the tip-sphere centre line: measured 14 mm short of the axis in depth and 20 mm low
    # (in a dev run), so the tips slid off round the back ridge; seat them RH_DEPTH past the axis and centre them on HX
    P = Pose(c - Rw @ sh.c + RH_DEPTH * d_w + 0.02 * R[:, 0], Rw)
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    q_open = sh.q(sh.w + sh.open_m)
    ye = min(float(q[1]) for q in ctx.info["constants"]["table"]["polygon"])
    pre = Pose(P.p - 0.07 * d_w, P.R)
    via = Pose(np.array([pre.p[0] + 0.06, ye - 0.14, pre.p[2]]), P.R)
    ch = FH.chain(ctx, "R", [via, pre, P], [q_open] * 3, ko)
    b = dict(shape=sh, knots=[x[0] for x in ch], errs=[err_mm(x[1]) for x in ch])
    print("PB rhold errs_mm", b["errs"], "c", np.round(c, 3).tolist(), flush=True)
    ctx.mark(skill="pb", event="rhold_plan", errs=b["errs"])
    bb["rhold"] = b
    return b


def tips_in_banana(ctx, side, tag):
    """DEV print: thumb / index / middle tip centres in the banana frame, mm (axial x, then the cross-section's
    components along flap a's direction (60 deg) and along the 330 deg face normal)."""
    p, R = bframe(ctx)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k._fk()
    out = {}
    for f, t in zip(("thumb", "index", "middle"), k.fingertips(side)):
        r = np.asarray(t, float) - bax(p, R, 0.0)
        out[f] = [round(1e3 * float(r @ R[:, 0])), round(1e3 * float(r @ bdir(R, 60.0))), round(1e3 * float(r @ bdir(R, 330.0)))]
    print("PB tips", tag, side, out, flush=True)


def rhold_touch(ctx):
    if not ctx.blackboard.get("rt_dbg"):
        ctx.blackboard["rt_dbg"] = True
        tips_in_banana(ctx, "R", "reach_end")
    F = SQ.pad_forces(ctx, "R", HOLD_ENTS, ("thumb", "index", "middle"))
    return F["thumb"] >= 1.0 and max(F["index"], F["middle"]) >= 1.0


def rhold_done(sk, ctx):
    ctx.blackboard["r_held"] = True
    ctx.blackboard["r_q"] = dict(sk.q)
    print("PB rhold squeeze", sk.reg.summary(), flush=True)
    tips_in_banana(ctx, "R", "squeezed")
    print("PB rhold contacts", sorted({(c["a"], c["b"], round(float(c["force"]), 1)) for c in ctx.obs["contacts"]
                                       if (BAN in c["a"] + c["b"] or "RightHand" in c["a"] + c["b"]) and float(c["force"]) > 0.05}), flush=True)


def lstem_geo(ctx):
    """Left tip pinch on the stem, the pinch axis along flap a's hinge axis (the stem can pivot in the pinch), the hand
    on flap a's side. Returns the pose function of the strip angle alpha (rad) and the shape."""
    bb = ctx.blackboard
    if "lstem" in bb:
        return bb["lstem"]
    p, R = bframe(ctx)
    sh = FK.TipShape.of(ctx, "L", 0.009, 20.0)
    X = R[:, 0]
    u_w, out = bdir(R, 330.0), bdir(R, 60.0)
    n = np.cross(X, out)
    H = bax(p, R, X_RIM) + R_HINGE * out
    S0 = bax(p, R, X_STEM)

    if SPSI is not None:     # the thumb on the stem's inner side (u = thumb -> fingers turned SPSI about the axis from
        # flap a's outward normal), tips across the stem: the outward snap pull is carried by the thumb's push, not by friction
        u0 = FH.rot_about(X, math.radians(SPSI)) @ out
        d0 = FH.rot_about(u0, math.radians(SGAM)) @ (-X)

    def pose(alpha, dz=0.0, back=0.0):
        Ra = FH.rot_about(n, alpha)
        S = H + Ra @ (S0 - H)
        if SPSI is not None:
            uu, dd = Ra @ u0, Ra @ d0
            Rw = FH.frame(sh.u, uu, sh.d, dd)
            return Pose(S + dz * (Ra @ X) + ST_U * uu + (SDEP - back) * dd - Rw @ sh.c, Rw)
        d_w = FH.rot_about(n, B0 + KAP * alpha) @ (-out)
        Rw = FH.frame(sh.u, u_w, sh.d, d_w)
        return Pose(S + dz * X + ST_U * u_w + (ST_DEPTH - back) * d_w + SOUT * (Ra @ out) - Rw @ sh.c, Rw)
    b = dict(shape=sh, pose=pose, out=out)
    bb["lstem"] = b
    return b


R_STEM = 0.0045
PUSH = E("PB_PUSH", "0") == "1"
PW = float(E("PB_PW", "0.030"))          # push: the hand's aperture (thumb pad surface to finger pads)
PPRESS = float(E("PB_PPR", "0.003"))     # thumb pad pressed this far into the stem's inner side in the pull
PDZ = float(E("PB_PDZ", "0.004"))
PDN = float(E("PB_PDN", "0.0"))         # the pull drives the thumb this far down the stem (friction: the push leans toward the cup, the LOWER hinge goes first)        # pinch centre along the axis from X_STEM


def _align(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else FH.rot_about(np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0]), math.pi)
    return FH.rot_about(v, math.atan2(np.linalg.norm(v), c))


def lpush_geo(ctx):
    """The stem snap as a thumb push. The thumb pad (its skin point, normal +z of the pad body) is placed on the
    stem's inner side with its normal along flap a's outward normal; the hand's spin about that normal is chosen at
    plan time (IK over the pull's strip angles, fingers clear of the banana). The hand turns with flap a about its
    lower hinge, so the outward pull is the thumb's normal force (geometric), not pinch friction."""
    bb = ctx.blackboard
    if "lpush" in bb:
        return bb["lpush"]
    p, R = bframe(ctx)
    sh = FK.TipShape.of(ctx, "L", 0.009, 20.0)
    X, out = R[:, 0], bdir(R, 60.0)
    n = np.cross(X, out)
    H = bax(p, R, X_RIM) + R_HINGE * out
    S0 = bax(p, R, X_STEM + PDZ)
    q_w = sh.q(PW)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q_w); k._fk()
    W = k.wrist("L")
    WR = np.asarray(W.R, float)
    off, zn = {}, None
    for ln in ("Thumb3_pad", "Index4_pad", "Middle4_pad", "Ring4_pad"):
        bp = k.body_pose("LeftHand" + ln)
        off[ln] = WR.T @ (np.asarray(bp.p, float) - np.asarray(W.p, float))
        if ln == "Thumb3_pad":
            zn = WR.T @ np.asarray(bp.R, float)[:, 2]
    k.sync(ctx.obs["mj_qpos"])
    Rw0 = _align(zn, out)

    def make(phi):
        def pose(alpha, back=0.0, press=PPRESS, up=0.0):
            Ra = FH.rot_about(n, alpha)
            S = H + Ra @ (S0 - H)
            Rw = Ra @ FH.rot_about(out, math.radians(phi)) @ Rw0
            T = S - (R_STEM - press) * (Ra @ out) - back * (Ra @ out) + up * (Ra @ X)
            return Pose(T - Rw @ off["Thumb3_pad"], Rw)
        return pose
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    rows = []
    phis = [float(E("PB_PPHI", "0"))] if E("PB_PPHI", "") else list(range(0, 360, 20))
    for phi in phis:
        pose = make(phi)
        errs = [err_mm(FH.solve(ctx, "L", pose(math.radians(a)), q_w, ko, restarts=True)) for a in (0.0, 25.0, 50.0)]
        P0 = pose(0.0)
        cl = []
        for ln in ("Index4_pad", "Middle4_pad", "Ring4_pad"):
            r = P0.p + np.asarray(P0.R) @ off[ln] - bax(p, R, 0.0)
            ax_ = float(r @ X); rad = float(np.linalg.norm(r - ax_ * X))
            cl.append((round(1e3 * ax_), round(1e3 * rad)))
        bad = sum(1 for a_, r_ in cl if (a_ < 82 and r_ < 26) or (a_ >= 82 and a_ < 106 and r_ < 9))
        rows.append((max(errs) + 50 * bad, phi, errs, cl))
    rows.sort(key=lambda r: r[0])
    print("PB lpush spin (score, phi, errs a0/25/50, fingers (axial, radial) mm):", rows[:4], flush=True)
    phi = rows[0][1]
    b = dict(shape=sh, pose=make(phi), out=out, S0=S0, H=H, n=n, q_w=q_w, phi=phi)
    bb["lpush"] = b
    return b


def lpush_reach(ctx):
    b = lpush_geo(ctx)
    sh = b["shape"]
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    q_open, q_w = sh.q(PW + 0.01), b["q_w"]
    W = wrist_now(ctx, "L")
    k0 = Pose(W.p + 0.07 * b["out"] + 0.02 * UP, W.R)
    k1 = Pose(k0.p + 0.07 * UP, W.R)
    ch = FH.chain(ctx, "L", [k0, k1, b["pose"](0.0, press=-0.003, up=0.035), b["pose"](0.0, press=-0.001)], [q_open, q_open, q_w, q_w], ko)
    errs = [err_mm(x[1]) for x in ch]
    print("PB lpush reach errs_mm", errs, flush=True)
    planned_links(ctx, "L", ch[-1][0], "push", ("Thumb3_pad", "Index4_pad", "Middle4_pad", ""))
    ctx.mark(skill="pb", event="lpush_plan", errs=errs)
    return [x[0] for x in ch]


def lpush_knots(ctx, n=6):
    b = lpush_geo(ctx)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    hq = b["q_w"]
    ch = FH.chain(ctx, "L", [b["pose"](A_END * (i + 1) / n, up=-PDN) for i in range(n)], [hq] * n, ko)
    errs = [err_mm(x[1]) for x in ch]
    print("PB lpush pull errs_mm", errs, "aL_deg", round(math.degrees(a_angle(ctx)), 1), flush=True)
    ctx.mark(skill="pb", event="lpull_plan", errs=errs)
    return [x[0] for x in ch]


def lstem_scan(ctx):
    """DEV (PB_SCAN=1): IK error of the stem pinch over hand pitch / thumb side, at strip angles 0 / 55 / 110 deg."""
    p, R = bframe(ctx)
    sh = FK.TipShape.of(ctx, "L", 0.009, 20.0)
    X, out = R[:, 0], bdir(R, 60.0)
    n = np.cross(X, out)
    H, S0 = bax(p, R, X_RIM) + R_HINGE * out, bax(p, R, X_STEM)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    hq = sh.q(sh.w)
    print("PB scan S0", np.round(S0, 3).tolist(), "out", np.round(out, 2).tolist(), flush=True)
    for psi in (-30.0, 0.0, 25.0, 50.0):
        u_w = FH.rot_about(X, math.radians(psi)) @ bdir(R, 330.0)
        for al in (0.0, 55.0, 110.0):
            row = []
            for be in (-135.0, -110.0, -90.0, -60.0, -30.0):
                S = H + FH.rot_about(n, math.radians(al)) @ (S0 - H)
                o_w = np.cross(X, u_w)                       # the hand's side of the stem (psi 0: flap a's side)
                d_w = FH.rot_about(np.cross(X, o_w), math.radians(be)) @ (-o_w)
                Rw = FH.frame(sh.u, u_w, sh.d, d_w)
                sol = FH.solve(ctx, "L", Pose(S - Rw @ sh.c, Rw), hq, ko, restarts=True)
                row.append(err_mm(sol))
            print(f"PB scan psi {psi:+.0f} u {np.round(u_w, 2).tolist()} alpha {al:.0f}: beta -135 -110 -90 -60 -30 errs_mm {row}", flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def key_scan(ctx):
    """DEV (PB_SCAN=2): key pinch on the stem, rolled about flap a's lower hinge."""
    from _lib import keypinch as KP
    p, R = bframe(ctx)
    X, out = R[:, 0], bdir(R, 60.0)
    n = np.cross(X, out)
    H = bax(p, R, X_RIM) + R_HINGE * out
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    for ph in ("middle", "proximal"):
        for ob in (0.0, 25.0):
            ks = KP.KeyShape.of(ctx, "L", phalanx=ph, oblique_deg=ob)
            hq = ks.q(0.009)
            for su in (1, -1):
                for sa in (1, -1):
                    for xs in (0.090,):
                        P = ks.wrist(bax(p, R, xs), su * out, sa * n, 0.009)
                        lw = P.R @ ks.line(0.009)
                        kn, rows = KP.roll_knots(ctx, "L", P, H, n, (0, 20, 40, 60, 80, 100, 115), hq, ko, arm_only=False)
                        print("PB key", ph, ob, "u", su, "a", sa, "line", np.round(lw, 2).tolist(), "wrist", np.round(P.p, 3).tolist(),
                              "errs", [r["err_mm"] for r in rows], "pron", [r.get("forearm_pron") for r in rows],
                              "mg", [r["margin"] for r in rows], flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def lstem_scan4(ctx):
    """DEV (PB_SCAN=4): stem pinch over the pinch axis u (thumb -> fingers) about the banana axis and the tips'
    direction d about u; IK errors at strip angles 0 / 25 / 50 deg (the hand co-rotating with share kap)."""
    p, R = bframe(ctx)
    sh = FK.TipShape.of(ctx, "L", 0.009, 20.0)
    X, out = R[:, 0], bdir(R, 60.0)
    n = np.cross(X, out)
    H, S0 = bax(p, R, X_RIM) + R_HINGE * out, bax(p, R, X_STEM)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    hq = sh.q(sh.w)
    dep = float(E("PB_SC4D", "0.006"))
    print("PB scan4 X", np.round(X, 2).tolist(), "out", np.round(out, 2).tolist(), "n", np.round(n, 2).tolist(), flush=True)
    for psi in range(0, 360, 30):
        u_w = FH.rot_about(X, math.radians(psi)) @ out
        best = []
        for gam in (0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330):
            d_w = FH.rot_about(u_w, math.radians(gam)) @ (-X)
            row = []
            for kap in (float(E("PB_SC4K", "1.0")),):
                for al in (0.0, 25.0, 50.0):
                    Ra = FH.rot_about(n, math.radians(al))
                    Rk = FH.rot_about(n, math.radians(kap * al))
                    S = H + Ra @ (S0 - H)
                    uu, dd = Rk @ u_w, Rk @ d_w
                    Rw = FH.frame(sh.u, uu, sh.d, dd)
                    sol = FH.solve(ctx, "L", Pose(S + dep * dd - Rw @ sh.c, Rw), hq, ko, restarts=True)
                    row.append(err_mm(sol))
            best.append((max(row), gam, row))
        best.sort()
        print(f"PB scan4 psi {psi:3d} u {np.round(u_w, 2).tolist()} best (maxerr, gam, errs):", best[:3], flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def lstem_reach(ctx):
    if E("PB_SCAN", "0") == "1":
        lstem_scan(ctx)
    if E("PB_SCAN", "0") == "4":
        lstem_scan4(ctx)
    if E("PB_SCAN", "0") == "2":
        key_scan(ctx)
    b = lstem_geo(ctx)
    sh = b["shape"]
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    q_open = sh.q(sh.w + sh.open_m)
    W = wrist_now(ctx, "L")
    P = b["pose"](0.0, dz=ST_DZ)
    # the open pick hand still has its fingers round the far ridge: back out on flap a's side first, rise over the
    # top, then come down on the stem (a dev run: the direct path left the tips 60 mm low, hooked on the banana)
    k0 = Pose(W.p + 0.07 * b["out"] + 0.02 * UP, W.R)
    k1 = Pose(k0.p + 0.07 * UP, W.R)
    ch = FH.chain(ctx, "L", [k0, k1, b["pose"](0.0, dz=ST_DZ, back=0.05), P], [q_open] * 4, ko)
    errs = [err_mm(x[1]) for x in ch]
    print("PB lstem reach errs_mm", errs, flush=True)
    ctx.mark(skill="pb", event="lstem_plan", errs=errs)
    return [x[0] for x in ch]


def lstem_done(sk, ctx):
    print("PB lstem squeeze", sk.reg.summary(), flush=True)
    tips_in_banana(ctx, "L", "squeezed")
    print("PB lstem contacts", sorted({(c["a"], c["b"], round(float(c["force"]), 1)) for c in ctx.obs["contacts"]
                                       if "LeftHand" in c["a"] + c["b"] and float(c["force"]) > 0.05}), flush=True)


def lstem_touch(ctx):
    if not ctx.blackboard.get("lt_dbg"):
        ctx.blackboard["lt_dbg"] = True
        tips_in_banana(ctx, "L", "reach_end")
    F = SQ.pad_forces(ctx, "L", STEM_ENT, ("thumb", "index", "middle"))
    return F["thumb"] >= 0.5 and max(F["index"], F["middle"]) >= 0.5


def lpull_knots(ctx, n=6):
    b = lstem_geo(ctx)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "L")
    ch = FH.chain(ctx, "L", [b["pose"](A_END * (i + 1) / n, dz=ST_DZ) for i in range(n)], [hq] * n, ko)
    errs = [err_mm(x[1]) for x in ch]
    print("PB lpull errs_mm", errs, flush=True)
    ctx.mark(skill="pb", event="lpull_plan", errs=errs)
    return [x[0] for x in ch]


# ---- phase 2: the snapped strip rests ~30 deg open; the hand lets the stem go and takes the strip's upper
# link flat between the thumb (inner face) and index + middle (outer ridge), tips along the hinge axis, and swings it
# down past 90 deg as a forearm roll about the cup rim (the hand turns with the strip)
TAB_S = float(E("PB_TS", "0.112"))               # pinch station along the strip from the cup rim
TAB_DEPTH = float(E("PB_TD", "0.007"))
TAB_AX = float(E("PB_TAX", "0.0"))
TAB_OFF = float(E("PB_TO", "0.003"))             # pinch centre toward the outer face (finger clearance on the way in)
TAB_N = float(E("PB_TN", "4"))
A2_END = math.radians(float(E("PB_A2", "120")))
A2K = lambda k: math.radians(float(E("PB_A2_" + k, "100" if k == "c" else E("PB_A2", "120"))))   # per strip
SWING_T = float(E("PB_SWT", "5.5"))
TAB_TIN = float(E("PB_TIN", "-1"))               # +1: thumb on the strip's inner face; -1: fingers inside, thumb on the ridge
TAB_KAP = float(E("PB_KAP2", "0.3"))
TAB_ENT = Ents((f"{BAN}_aU",))


FLAP_DEG = {"a": 60.0, "b": 180.0, "c": 300.0}
FLAP_SG = {"a": -1.0}                            # the hand's heading along the hinge axis (a: toward -n, from the body side); b / c: chosen at plan time
TIP_S = float(E("PB_HS", "0.151"))               # the hooking finger's station behind the tab of flaps b / c (the tab: 144-152 mm from the rim)
HOOK_OFF = float(E("PB_HO", "0.0075"))
HOOK_AP = float(E("PB_HAP", "0.03"))
A_HOOK = math.radians(float(E("PB_AH", "40")))
AH = lambda k: math.radians(float(E("PB_AH_" + k, E("PB_AH", "40"))))   # per strip


def sfx(k):
    return "" if k == "a" else "_" + k


def fgeo(ctx, k, pR=None):
    p, R = pR if pR is not None else bframe(ctx)
    X, out = R[:, 0], bdir(R, FLAP_DEG[k])
    return dict(p=p, R=R, X=X, out=out, n=np.cross(X, out), H=bax(p, R, X_RIM) + R_HINGE * out)


def ltab_geo0(ctx, k="a"):
    return fgeo(ctx, k)


def a_angle(ctx, k="a"):
    return float(ctx.obs["extra"].get(f"{BAN}_{k}L_x", 0.0))


def strip_pose(sh, g, a0, sg, s, off, depth, tin=None, kap=None):
    """Pose function of the flat strip pinch on flap geometry g: tips along the hinge axis (heading sg * n), thumb on
    the outer face, fingers on the inner; the hand follows the strip's turn by the share TAB_KAP from a0."""
    n, X, out, H = g["n"], g["X"], g["out"], g["H"]
    tin = TAB_TIN if tin is None else tin
    if abs(sg) >= 2.0:
        # DOWN mode (|sg| = 2): the fingers point down the strip toward its hinge (tilted inward by PB_DB), the hand
        # above the strip's top end / beyond it; the hand rolls with the strip by the share PB_DKAP from a0 (the human
        # pinch-and-pull-down; keeps the hand off the loose flesh, which leans out of the opposite gap)
        db = math.radians(float(E("PB_DB", "15")))
        f0 = math.cos(db) * (-X) - math.sin(db) * out
        kap = float(E("PB_DKAP", "0.0")) if kap is None else kap

        def pose_d(alpha, back=0.0, ds=0.0):
            Ra = FH.rot_about(n, alpha)
            Rk = FH.rot_about(n, a0 + kap * (alpha - a0))
            fwd = Rk @ f0
            No = tin * (Rk @ out)
            No = No - (No @ fwd) * fwd
            No = No / np.linalg.norm(No)
            Rw = FH.frame(sh.u, No, sh.d, fwd)
            c = H + Ra @ ((s + ds) * X) + off * (Ra @ out)
            return Pose(c + (depth - back) * fwd - Rw @ sh.c, Rw)
        return pose_d
    fwd = sg * n

    kp_ = TAB_KAP if kap is None else kap

    def pose(alpha, back=0.0, ds=0.0):
        Ra = FH.rot_about(n, alpha)
        No = tin * (FH.rot_about(n, a0 + kp_ * (alpha - a0)) @ out)
        Rw = FH.frame(sh.u, No, sh.d, fwd)
        c = H + Ra @ ((s + ds) * X) + off * (Ra @ out)
        return Pose(c + (depth - back) * fwd - Rw @ sh.c, Rw)
    return pose


def ltab_geo(ctx, k="a"):
    bb = ctx.blackboard
    key = "ltab" + sfx(k)
    if key in bb:
        return bb[key]
    sh = FK.TipShape.of(ctx, "L", 0.004, 20.0, open_m=float(E("PB_TOP", "0.05")))
    g = fgeo(ctx, k)
    a0 = a_angle(ctx, k)
    sg = FLAP_SG.get(k) or bb.get("sg_" + k, -1.0)
    tin, kap = bb.get("tin_" + k), None
    # the down-mode hand attitude is referenced to the CLOSED strip (aref 0) even when the strip already stands
    # open (c falls open by itself at the flesh-upright attitude): the attitude the plan-time scan found reachable
    aref = 0.0 if (k == "c" and E("PB_AREF", "1") == "1") else a0
    cands = [tuple(float(v) for v in it.split(":")) for it in E("PB_TCAND_" + k, "2:1:0;2:1:0.15" if k == "c" else "").split(";") if it]
    if cands:
        # the re-pinch heading chosen on the ACTUAL frame (the cup pinch pivots: the plan-time prediction missed by 50-90 mm)
        ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
        best = None
        for sg_, tin_, kap_ in cands:
            ps = strip_pose(sh, g, aref if abs(sg_) >= 2.0 else a0, sg_, float(E("PB_TS_" + k, "0.13" if k == "c" else str(TAB_S))) + TAB_AX, float(E("PB_TO_" + k, str(TAB_OFF))), TAB_DEPTH, tin_, kap_)
            er = [err_mm(FH.solve(ctx, "L", ps(a0, back=TAB_BACK), sh.q(sh.w + sh.open_m), ko, restarts=True)),
                  err_mm(FH.solve(ctx, "L", ps(a0), sh.q(sh.w + sh.open_m), ko, restarts=True))]
            er += [err_mm(FH.solve(ctx, "L", ps(a0 + (A2K(k) - a0) * f), sh.q(sh.w), ko, restarts=True)) for f in (0.33, 0.66, 1.0)]
            print("PB tcand", k, sg_, tin_, kap_, "errs_mm", er, flush=True)
            sc = max(er[:4]) + 0.3 * er[4]
            if best is None or sc < best[0]:
                best = (sc, sg_, tin_, kap_)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        _, sg, tin, kap = best
        print("PB tcand chosen", k, best, flush=True)
    if k == "c" and E("PB_CKAPS", "") and "kapsel_c" in bb:   # the kap the holder scan chose with the yaw
        kap = bb["kapsel_c"]
        print("PB kapsel c", kap, flush=True)
    elif E("PB_KAP_" + k, ""):     # the hand rolls with the strip by this share in the swing (kap 0 wedges the turning strip in the pinch: 100-140 N)
        kap = float(E("PB_KAP_" + k, "0"))
    b = dict(shape=sh, pose=strip_pose(sh, g, aref if abs(sg) >= 2.0 else a0, sg, float(E("PB_TS_" + k, "0.13" if k == "c" else str(TAB_S))) + TAB_AX, float(E("PB_TO_" + k, str(TAB_OFF))), TAB_DEPTH, tin, kap), X=g["X"], out=g["out"], n=g["n"], a0=a0, sg=sg, g=g)
    bb[key] = b
    return b


def ltab_scan(ctx):
    """DEV (PB_SCAN=3): IK error of the flat strip pinch over the tips' heading about the strip normal."""
    p, R = bframe(ctx)
    sh = FK.TipShape.of(ctx, "L", 0.004, 20.0)
    X, out = R[:, 0], bdir(R, 60.0)
    n = np.cross(X, out)
    H = bax(p, R, X_RIM) + R_HINGE * out
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    hq = sh.q(sh.w)
    print("PB tscan H", np.round(H, 3).tolist(), "n", np.round(n, 2).tolist(), "wrist", np.round(wrist_now(ctx, "L").p, 3).tolist(), flush=True)
    for flip in (1, -1):
        for th in (150, 165, 180, 195, 210):
            row = []
            for al in (32.0, 50.0, 70.0, 90.0, 100.0, 112.0):
                Ra = FH.rot_about(n, math.radians(al))
                No = flip * (Ra @ out)
                d_w = FH.rot_about(Ra @ out, math.radians(th)) @ n
                Rw = FH.frame(sh.u, No, sh.d, d_w)
                c = H + Ra @ (TAB_S * X)
                sol = FH.solve(ctx, "L", Pose(c - Rw @ sh.c, Rw), hq, ko, restarts=True)
                row.append(err_mm(sol))
            print(f"PB tscan thumb {'in' if flip > 0 else 'out'} heading {th}: alpha 32 50 70 90 100 112 errs_mm {row}", flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def planned_tips(ctx, side, q, tag, k="a"):
    """FK of a planned joint target: thumb / index / middle pads in the banana frame [axial, out60, n330] mm."""
    kn = ctx.kin
    kn.sync(ctx.obs["mj_qpos"]); kn.set_commanded(ctx.cmd.targets); kn.set_commanded(q); kn._fk()
    p_, R_ = bframe(ctx)
    pre = "LeftHand" if side == "L" else "RightHand"
    o = {}
    for bn in ("Thumb3_pad", "Index4_pad", "Middle4_pad"):
        r = np.asarray(kn.body_pose(pre + bn).p, float) - bax(p_, R_, 0.0)
        o[bn[:-5]] = [round(1e3 * float(r @ R_[:, 0])), round(1e3 * float(r @ bdir(R_, FLAP_DEG[k]))), round(1e3 * float(r @ bdir(R_, FLAP_DEG[k] - 90.0)))]
    kn.sync(ctx.obs["mj_qpos"])
    print("PB planned", tag, k, o, flush=True)
    return o


TILT = math.radians(float(E("PB_TILT", "35")))   # the holding hand tilts the banana's top away from the open strip
TILT_UP = float(E("PB_TUP", "0.05"))
TILT_T = float(E("PB_TT", "1.2"))
TABS = E("PB_TABS", "1") == "1"                 # the first tilt goes to a fixed banana pose (world) for strip a
TILT_P = json.loads(E("PB_TILTP", "[0.0441, 0.1847, 0.9025]"))                  # ... the pose an earlier baked chain peeled strip a at (m; quat w x y z)
TILT_Q = json.loads(E("PB_TILTQ", "[0.7918, 0.0390, -0.5941, 0.1360]"))
UNTILT_P = [0.0073, 0.1943, 0.9076]               # ... and changed the hold at (after R_untilt)
UNTILT_Q = [0.5961, 0.0232, -0.7681, 0.2328]
TAB_BACK = float(E("PB_TB", "0.09"))


def rtilt_knots(ctx, n=4):
    """The right hand turns the held banana about flap a's hinge axis (top away from the open strip) and raises it, so
    the strip's 90 deg position is ~TILT above the horizontal and clear of the table."""
    p, R = bframe(ctx)
    ctx.blackboard.setdefault("R0", R.copy())    # the upright frame before the first tilt
    X, out = R[:, 0], bdir(R, 60.0)
    nn = np.cross(X, out)
    c = bax(p, R, HX)
    W = wrist_now(ctx, "R")
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "R")
    poses = []
    if TABS:   # tilt to a fixed peeling pose of the banana (world), whatever the snap left it at (the strip-a re-pinch
        # and swing are planned for this pose; an earlier baked chain peeled strip a at it)
        poses = held_to(ctx, "R", TILT_P, TILT_Q, n, "tilt")
    else:
        for i in range(1, n + 1):
            u = i / n
            Rr = FH.rot_about(nn, -TILT * u)
            poses.append(Pose(c + u * TILT_UP * UP + Rr @ (W.p - c), Rr @ W.R))
    ch = FH.chain(ctx, "R", poses, [hq] * n, ko)
    errs = [err_mm(x[1]) for x in ch]
    print("PB rtilt errs_mm", errs, flush=True)
    ctx.mark(skill="pb", event="rtilt_plan", errs=errs)
    return [x[0] for x in ch]


def lstem_off(ctx):
    """Off the stem along the strip's own line, then out of the strip's swing plane toward the body."""
    g = ltab_geo0(ctx)
    W = wrist_now(ctx, "L")
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    k0 = Pose(W.p + 0.06 * (FH.rot_about(g["n"], a_angle(ctx)) @ g["X"]), W.R)
    k1 = Pose(k0.p + (TAB_BACK + 0.03) * g["n"], W.R)
    hq = hand_cmd(ctx, "L")
    ch = FH.chain(ctx, "L", [k0, k1], [hq, hq], ko)
    print("PB lstem off errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def ltab_reach(ctx, k="a"):
    if E("PB_SCAN", "0") == "3":
        ltab_scan(ctx)
    b = ltab_geo(ctx, k)
    sh = b["shape"]
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    q_open = sh.q(sh.w + sh.open_m)
    a0 = b["a0"]
    # out of the strip's swing plane (hinge axis), turn the hand there, and come in along the hinge axis with the
    # strip between the open pads
    seed = None
    if TSEED:   # pick the arm's IK branch for the pinch by the whole swing that follows (the swing is warm-started
        # from the pinch posture; from a posture left by another stage it drifted 48 mm off its path in a dev run)
        hq_ = sh.q(sh.w)
        swp = [b["pose"](a0 + (A2K(k) - a0) * (i + 1) / 7) for i in range(7)]
        cands = [("now", None)]
        for tag, P_ in (("pinch", b["pose"](a0)), ("mid", swp[3]), ("end", swp[-1])):
            cands.append((tag, FH.arm_q(FH.solve(ctx, "L", P_, hq_, ko, restarts=True), "L", hq_)))
        rows = []
        for tag, sd in cands:
            c0 = FH.chain(ctx, "L", [b["pose"](a0)], [q_open], ko, seed=sd)
            cs = FH.chain(ctx, "L", swp, [hq_] * 7, ko, seed=c0[-1][0])
            rows.append((max([err_mm(c0[0][1])] + [err_mm(x[1]) for x in cs]), tag, c0[-1][0]))
        rows.sort(key=lambda r: r[0])
        print("PB ltab seed", k, [(r[1], r[0]) for r in rows], flush=True)
        if rows[0][1] != "now" and rows[0][0] < [r for r in rows if r[1] == "now"][0][0] - 2.0:
            seed = rows[0][2]
    if seed is not None:
        ch = FH.chain(ctx, "L", [b["pose"](a0)], [q_open], ko, seed=seed)
        ch = FH.chain(ctx, "L", [b["pose"](a0, back=TAB_BACK)], [q_open], ko, seed=ch[0][0]) + ch
    else:
        ch = FH.chain(ctx, "L", [b["pose"](a0, back=TAB_BACK), b["pose"](a0)], [q_open, q_open], ko)
    errs = [err_mm(x[1]) for x in ch]
    print("PB ltab reach", k, "a0_deg", round(math.degrees(a0), 1), "errs_mm", errs, flush=True)
    for i, x in enumerate(ch):
        planned_tips(ctx, "L", x[0], f"tab_knot{i}", k)
    hq = sh.q(sh.w)
    sw = FH.chain(ctx, "L", [b["pose"](a0 + (A2K(k) - a0) * (i + 1) / 7) for i in range(7)], [hq] * 7, ko, seed=ch[-1][0])
    print("PB lswing preview errs_mm", [err_mm(x[1]) for x in sw], flush=True)
    ctx.mark(skill="pb", event="ltab_plan" + sfx(k), errs=errs, a0=a0)
    return [x[0] for x in ch]


def ltab_touch(ctx, k="a"):
    F = SQ.pad_forces(ctx, "L", Ents((f"{BAN}_{k}U",)), ("thumb", "index", "middle"))
    return F["thumb"] >= 0.5 and max(F["index"], F["middle"]) >= 0.5


def ltab_done(sk, ctx, k="a"):
    print("PB ltab squeeze", k, sk.reg.summary(), "L_deg", round(math.degrees(a_angle(ctx, k)), 1), flush=True)
    print("PB ltab contacts", sorted({(c["a"], c["b"], round(float(c["force"]), 1)) for c in ctx.obs["contacts"]
                                      if "LeftHand" in c["a"] + c["b"] and float(c["force"]) > 0.05}), flush=True)


def lswing_knots(ctx, k="a", n=7):
    b = ltab_geo(ctx, k)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "L")
    a0 = a_angle(ctx, k)
    angs = [a0 + (A2K(k) - a0) * (i + 1) / n for i in range(n)]
    hqs = [hq] * n
    crel = E("PB_CREL_" + k, "")
    if crel:
        # the pinch opens by PB_CRELW (m of aperture) from the strip angle PB_CREL_<k> on: the turning strip no longer
        # wedges between the pads (a fixed pinch reached 140 N past ~62 deg); the thumb on the strip's trailing (inner)
        # face keeps pushing it down along the rest of the swing (a pinch, then a push)
        sh = b["shape"]
        qo, qw = sh.q(sh.w + float(E("PB_CRELW", "0.008"))), sh.q(sh.w)
        hop = {j: hq[j] + (qo[j] - qw[j]) for j in hq if j in qo and j in qw}
        hop.update({j: hq[j] for j in hq if j not in hop})
        hqs = [hop if a >= math.radians(float(crel)) else hq for a in angs]
    ch = FH.chain(ctx, "L", [b["pose"](a) for a in angs], hqs, ko)
    errs = [err_mm(x[1]) for x in ch]
    print("PB lswing", k, "a0_deg", round(math.degrees(a0), 1), "errs_mm", errs, "rel_from", crel or None, flush=True)
    ctx.mark(skill="pb", event="lswing_plan" + sfx(k), errs=errs)
    return [x[0] for x in ch]


def ltab_re(ctx, k):
    """If strip k moved during the approach (c falls / is nudged open by 30 deg in dev runs), re-plan the down-mode pinch
    on its present angle: back out along the strip, then in again; otherwise hold."""
    bb = ctx.blackboard
    b = ltab_geo(ctx, k)
    a = a_angle(ctx, k)
    if abs(a - b["a0"]) < math.radians(float(E("PB_REDEG", "6"))):
        print("PB ltab re", k, "not needed: a0", round(math.degrees(b["a0"]), 1), "now", round(math.degrees(a), 1), flush=True)
        return [commanded(ctx, FH.arm_names(ctx.info, "L") + FH.hand_names(ctx.info, "L"))]
    bb.pop("ltab" + sfx(k), None)
    b = ltab_geo(ctx, k)
    sh = b["shape"]
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    q_open = sh.q(sh.w + sh.open_m)
    W = wrist_now(ctx, "L")
    ch = FH.chain(ctx, "L", [Pose(W.p + 0.04 * UP, W.R), b["pose"](b["a0"], back=TAB_BACK), b["pose"](b["a0"])], [q_open] * 3, ko)
    print("PB ltab re", k, "a0_deg", round(math.degrees(b["a0"]), 1), "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def settled(c, flag, k):
    """The flag is set and (for c) the strip has stopped moving for PB_SETTLE s (c falls open by itself at some
    holder attitudes: 0 -> 29 deg in 0.2 s after the tilt in a dev run; a pinch planned before that misses)."""
    bb = c.blackboard
    if not bb.get(flag):
        return False
    if k != "c":
        return True
    a = a_angle(c, k)
    t = float(c.t)
    if "set_a" not in bb or abs(a - bb["set_a"]) > math.radians(1.0):
        bb["set_a"], bb["set_t"] = a, t
        return False
    return t - bb["set_t"] >= float(E("PB_SETTLE", "0.8"))


def repinch_steps(k, after, flag):
    """The flat re-pinch of flap k's opened strip and its swing down past 90 deg (the same recipe for a, b, c)."""
    eL = EFF("L")
    dig = ("thumb", "index", "middle")
    x = sfx(k)
    return [
        Step("L_tab_reach" + x, FH.JointPath("L", lambda c: ltab_reach(c, k), T=float(E("PB_TRT_" + k, E("PB_TRT", "2.0"))), name="L_tab_reach" + x), lane="L", after=after,
             when=lambda c: settled(c, flag, k)),
        *([Step("L_tab_re" + x, FH.JointPath("L", lambda c: ltab_re(c, k), T=float(E("PB_TRE", "1.0")), name="L_tab_re" + x), lane="L", after="L_tab_reach" + x)]
          if k == "c" else []),
        Step("L_tab_close" + x, FK.LazyHandTo("L", lambda c: (lambda sh: sh.q(0.001))(ltab_geo(c, k)["shape"]), T=0.5,
                                              efforts=eL, until=lambda c: ltab_touch(c, k), name="L_tab_close" + x), lane="L",
             after=("L_tab_re" + x) if k == "c" else ("L_tab_reach" + x)),
        Step("L_tab_sq" + x, SQ.Squeeze("L", Ents((f"{BAN}_{k}U",)), dig, target_N=float(E("PB_TN_" + k, "2.5" if k == "c" else str(TAB_N))), hold_s=0.05, on_done=lambda sk, c: ltab_done(sk, c, k), drift_mm=25.0,
                                       drift_deg=25.0, name="L_tab_sq" + x), lane="L", after="L_tab_close" + x),
        Step("L_swing" + x, FH.JointPath("L", lambda c: lswing_knots(c, k), T=SWING_T, efforts=eL, hold_s=0.5, name="L_swing" + x,
                                         stiff=({"L_arm": float(E("PB_SWSTF_c", "1.0"))} if k == "c" else None)), lane="L", after="L_tab_sq" + x),
    ]


def tab_steps():
    eL, eR = EFF("L"), EFF("R")
    dig = ("thumb", "index", "middle")
    return [
        Step("L_stem_open", FK.LazyHandTo("L", lambda c: (c.blackboard.__setitem__("a_open", True), (lambda sh: sh.q(sh.w + sh.open_m))(lstem_geo(c)["shape"]))[1], T=0.3,
                                          name="L_stem_open"), lane="L", after="L_pull"),
        Step("L_stem_off", FH.JointPath("L", lstem_off, T=0.8, name="L_stem_off"), lane="L", after="L_stem_open"),
        Step("R_tilt", FH.JointPath("R", rtilt_knots, T=TILT_T, efforts=eR, hold_s=0.15, name="R_tilt"), lane="R", after="R_keep"),
        Step("R_keep2", FH.JointPath("R", lambda c: (c.blackboard.__setitem__("tilted", True), [commanded(c, FH.arm_names(c.info, "R") + FH.hand_names(c.info, "R"))])[1], T=0.1,
                                     efforts=eR, hold_s=float(E("PB_KEEP", "50")), name="R_keep2", timeout_s=70.0, until=lambda c: bool(c.blackboard.get("a_off2") or c.blackboard.get("pb_ctr"))), lane="R", after="R_tilt"),
        *repinch_steps("a", "L_stem_off", "tilted"),
    ]


# ---- strips b and c (ON by default (PB_BC=0 gives the a-only chain). The cup hold is a two-pad pinch (a free pivot); with the pads shifted 14 mm toward flap a (PB_D02) it held through b in a dev run. c is off (PB_C=1): its left swing is out of reach at this hold)
# (unshifted, it pivoted 15-30 deg once the left hand let go and b shut again).
# Sequence: the right hold moves down onto the 25 mm cup (below the lower hinges) while the left hand
# steadies the banana by its upper half; then per flap: tilt about its hinge axis, hook the tab open with a fingertip,
# re-pinch the opened strip flat and swing it down (repinch_steps, as for a)
XL = float(E("PB_XL", "0.03"))
HX2 = float(E("PB_HX2", "-0.083"))
UPV = E("PB_UPV", "0") == "1"                  # un-tilt to the true vertical before the hold change
LEAN = math.radians(float(E("PB_LEAN", "0")))   # ... leaned toward 240 by this (deg)
RDX, RDY = float(E("PB_RDX", "0")), float(E("PB_RDY", "0"))   # shift of the banana (world x / y, m) in the un-tilt
RSTF = {"R_arm": float(E("PB_RSTF", "1.0"))}   # the right arm idles at 0.5 from the start (log stiffness): the cup reach sagged 10-30 mm
D02 = 1e-3 * float(E("PB_D02", "14"))           # cup hold: pads' target shift toward 60 (mm)
RUP = float(E("PB_RUP", "0"))                   # raise of the banana in the un-tilt before the hold change (m)
RH_DEPTH2 = float(E("PB_RHD2", E("PB_RHD", "0.022")))   # the cup hold depth (palm toward the cup: +)
PHI2 = math.radians(float(E("PB_PHI", "40")))    # the cup hold comes from below-right: fingers up the faces by PHI2
ST_N = float(E("PB_STN", "6"))
ST_ENTS = Ents(tuple(f"{BAN}_{k}" for k in ("bU", "cU", "bL", "cL")) + (BAN,))
HOLD2_ENTS = Ents((BAN, f"{BAN}_bL", f"{BAN}_cL"))


def pads(ctx, side, q):
    """FK of a planned joint target: {digit: world pad centre}."""
    kn = ctx.kin
    kn.sync(ctx.obs["mj_qpos"]); kn.set_commanded(ctx.cmd.targets); kn.set_commanded(q); kn._fk()
    pre = "LeftHand" if side == "L" else "RightHand"
    o = {d: np.asarray(kn.body_pose(pre + bn).p, float).copy() for d, bn in (("thumb", "Thumb3_pad"), ("index", "Index4_pad"), ("middle", "Middle4_pad"))}
    kn.sync(ctx.obs["mj_qpos"])
    return o


def keep_step(side, name, after, until=None, flag=None):
    def knots(c):
        if flag:
            c.blackboard[flag] = True
        return [commanded(c, FH.arm_names(c.info, side) + FH.hand_names(c.info, side))]
    return Step(name, FH.JointPath(side, knots, T=0.1, efforts=EFF(side), hold_s=float(E("PB_KEEP", "50")), name=name, timeout_s=70.0, until=until),
                lane=side, after=after)


LSTCLR = 1e-3 * float(E("PB_LSTCLR", "6"))   # min strip-a clearance (m) of the steady reach; 0 = off


def lst_chain(ctx, P, d_w, qP, sol, q_open, ko):
    pre = Pose(P.p - 0.08 * d_w, P.R)
    c1 = FH.chain(ctx, "L", [pre], [q_open], ko, seed=qP)
    W = wrist_now(ctx, "L")
    c0 = FH.chain(ctx, "L", [Pose(np.array([W.p[0], W.p[1], pre.p[2] + 0.02]), W.R)], [hand_cmd(ctx, "L")], ko)
    return [c0[0], c1[0], (qP, sol)]


def lsteady_plan(ctx):
    bb = ctx.blackboard
    if "lst" in bb:
        return bb["lst"]
    p, R = bframe(ctx)
    sh = FK.TipShape.of(ctx, "L", 0.039, 20.0)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    q_open = sh.q(sh.w + sh.open_m)
    u_w = bdir(R, 330.0)
    best = None
    if LSTCLR:
        import mujoco  # noqa: F401
        m_ = ctx.kin.m
        hg = _cgeoms(m_, lambda nm: nm.startswith("LeftHand"))
        pg = _cgeoms(m_, lambda nm: nm in (BAN + "_aU", BAN + "_aL"))
    for phi in (0.0, -25.0, 25.0, -50.0, 50.0):      # the hand's heading about the pinch axis: the first that solves
        d_w = FH.rot_about(u_w, math.radians(phi)) @ bdir(R, 240.0)
        Rw = FH.frame(sh.u, u_w, sh.d, d_w)
        P = Pose(bax(p, R, XL) - Rw @ sh.c + RH_DEPTH * d_w, Rw)
        for _ in range(2):
            sol = FH.solve(ctx, "L", P, q_open, ko, restarts=True)
            pd = pads(ctx, "L", FH.arm_q(sol, "L", q_open))
            m = 0.5 * (pd["index"] + pd["middle"]) - bax(p, R, XL)
            dd = bdir(R, 240.0)
            mu = (0.5 * (pd["thumb"] + 0.5 * (pd["index"] + pd["middle"])) - bax(p, R, XL)) @ u_w
            P = Pose(P.p - (m @ R[:, 0]) * R[:, 0] - (m @ dd) * dd - mu * u_w, Rw)
        sol = FH.solve(ctx, "L", P, q_open, ko, restarts=True)
        e = err_mm(sol)
        if not LSTCLR:
            print("PB lsteady heading", phi, "err_mm", e, flush=True)
            if best is None or e < best[0] - 0.5:
                best = (e, P, d_w, FH.arm_q(sol, "L", q_open), sol)
            if e < 1.0:
                break
            continue
        # the reach is also scored for clearance of the hanging strip a along the joint path (a dev run: the heading
        # -25 path swept the little finger through strip a, 13 N, and knocked the banana out of the right hold)
        qP_ = FH.arm_q(sol, "L", q_open)
        ch_ = lst_chain(ctx, P, d_w, qP_, sol, q_open, ko)
        cl = path_clear(ctx, commanded(ctx, FH.arm_names(ctx.info, "L") + FH.hand_names(ctx.info, "L")), [x[0] for x in ch_[:2]], hg, pg)
        print("PB lsteady heading", phi, "err_mm", e, "clear_mm", round(1e3 * cl, 1), flush=True)
        sc = (e < 1.5) * 1.0 + (cl > LSTCLR) * 2.0
        if best is None or sc > best[-1]:
            best = (e, P, d_w, qP_, sol, ch_, sc)
        if sc >= 3.0:
            break
    if LSTCLR:
        e, P, d_w, qP, sol, ch, _ = best
    else:
        e, P, d_w, qP, sol = best
        ch = lst_chain(ctx, P, d_w, qP, sol, q_open, ko)
    bb["lst_err"] = e
    b = dict(shape=sh, knots=[x[0] for x in ch], pre=ch[1][0])
    print("PB lsteady errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    planned_tips(ctx, "L", ch[-1][0], "lsteady")
    bb["lst"] = b
    return b


def planned_links(ctx, side, q, tag, links):
    """DEV print: link origins of a planned joint target in the banana frame [axial, out60, n330] mm ('' = the palm body)."""
    kn = ctx.kin
    kn.sync(ctx.obs["mj_qpos"]); kn.set_commanded(ctx.cmd.targets); kn.set_commanded(q); kn._fk()
    p, R = bframe(ctx)
    pre = "LeftHand" if side == "L" else "RightHand"
    o = {}
    for ln in links:
        r = np.asarray(kn.body_pose(pre + ln).p, float) - bax(p, R, 0.0)
        o[ln or "Palm"] = [round(1e3 * float(r @ R[:, 0])), round(1e3 * float(r @ bdir(R, 60.0))), round(1e3 * float(r @ bdir(R, 330.0)))]
    kn.sync(ctx.obs["mj_qpos"])
    print("PB planned links", tag, side, o, flush=True)


def lst_touch(ctx):
    F = SQ.pad_forces(ctx, "L", ST_ENTS, ("thumb", "index", "middle"))
    return F["thumb"] >= 1.0 and max(F["index"], F["middle"]) >= 1.0


def rh2_target(ctx, sh, ko, q_open, tag):
    """The cup hold's wrist pose from the banana pose measured NOW (called again after the banana settles)."""
    p, R = bframe(ctx)
    X = R[:, 0]
    u_w, d0 = bdir(R, 330.0), bdir(R, 60.0)
    best = None
    for phi in [float(v) for v in E("PB_PHIS", "40,25,55,10").split(",")]:   # fingers up the cup's faces by phi: the first that solves
        d_w = math.cos(math.radians(phi)) * d0 + math.sin(math.radians(phi)) * X
        Rw = FH.frame(sh.u, u_w, sh.d, d_w)
        P = Pose(bax(p, R, HX2) - Rw @ sh.c + RH_DEPTH2 * d_w, Rw)
        tgt = bax(p, R, HX2) + D02 * d0      # the pads' target, shifted toward 60 (the middle tip further under the bottom face)
        for _ in range(3):
            sol = FH.solve(ctx, "R", P, q_open, ko, restarts=True)
            pd = pads(ctx, "R", FH.arm_q(sol, "R", q_open))
            m = 0.5 * (pd["index"] + pd["middle"]) - tgt
            mu = (0.5 * (pd["thumb"] + 0.5 * (pd["index"] + pd["middle"])) - tgt) @ u_w
            P = Pose(P.p - (m @ X) * X - (m @ d0) * d0 - mu * u_w, Rw)
        sol = FH.solve(ctx, "R", P, q_open, ko, restarts=True)
        e = err_mm(sol)
        print("PB rshift heading", tag, phi, "err_mm", e, flush=True)
        if best is None or e < best[0] - 0.5:
            best = (e, P, d_w, FH.arm_q(sol, "R", q_open), sol)
        if e < 1.0:
            break
    return best, p, R


RH2RE = E("PB_RH2RE", "1") == "1"     # R_shift ends at the pre knot; R_shift2 re-plans the hold from the settled banana


def rshift_plan(ctx):
    bb = ctx.blackboard
    if "rh2" in bb:
        return bb["rh2"]
    sh = bb["rhold"]["shape"]
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    q_open = sh.q(sh.w + sh.open_m)
    W = wrist_now(ctx, "R")
    d0 = bdir(bframe(ctx)[1], 60.0)
    k0 = Pose(W.p - 0.05 * d0, W.R)
    best, p, R = rh2_target(ctx, sh, ko, q_open, "plan")
    _, P, d_w, qP, sol = best
    pre = Pose(P.p - 0.06 * d_w, P.R)
    c1 = FH.chain(ctx, "R", [pre], [q_open], ko, seed=qP)
    c0 = FH.chain(ctx, "R", [k0], [q_open], ko)
    ch = [c0[0], c1[0], (qP, sol)]
    print("PB rshift errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    planned_tips(ctx, "R", ch[-1][0], "rshift")
    planned_links(ctx, "R", ch[-1][0], "rshift", ("", "Index2", "Middle2", "Ring2", "Thumb2"))
    bb["rh2"] = dict(knots=[x[0] for x in (ch[:2] if RH2RE else ch)], qP=qP)
    bb["ban_before_shift"] = (p.copy(), R.copy())
    return bb["rh2"]


def rshift_fin(ctx):
    """The hold re-planned from the banana pose measured at the pre knot (it settles into the left steady grip
    after the right hand lets go: in a dev run it moved 7-9 mm, and a hold planned on the old pose sat off-centre and slid off)."""
    bb = ctx.blackboard
    if "rh2f" in bb:
        return bb["rh2f"]
    sh = bb["rhold"]["shape"]
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    q_open = sh.q(sh.w + sh.open_m)
    p0, R0 = bb["ban_before_shift"]
    best, p, R = rh2_target(ctx, sh, ko, q_open, "fin")
    _, P, d_w, qP, sol = best
    pre = Pose(P.p - float(E("PB_RH2PRE", "0.03")) * d_w, P.R)
    c1 = FH.chain(ctx, "R", [pre], [q_open], ko, seed=qP)
    ch = [c1[0], (qP, sol)]
    print("PB rshift fin: banana moved mm", round(1e3 * float(np.linalg.norm(p - p0)), 1), "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    planned_tips(ctx, "R", qP, "rshift_fin")
    bb["rh2f"] = dict(knots=[x[0] for x in ch])
    bb["ban_before_shift"] = (p.copy(), R.copy())
    return bb["rh2f"]


def rh2_touch(ctx):
    F = SQ.pad_forces(ctx, "R", HOLD2_ENTS, ("thumb", "index", "middle"))
    return F["thumb"] >= 1.0 and max(F["index"], F["middle"]) >= 1.0


def rh2_done(sk, ctx):
    bb = ctx.blackboard
    bb["r2"] = True
    p0, R0 = bb["ban_before_shift"]
    p, R = bframe(ctx)
    print("PB rh2 squeeze", "aL_deg", round(math.degrees(a_angle(ctx)), 1), sk.reg.summary(), "banana moved mm", round(1e3 * float(np.linalg.norm(p - p0)), 1), "deg",
          round(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R @ R0.T) - 1) / 2)))), 1), flush=True)
    tips_in_banana(ctx, "R", "rh2")
    print("PB rh2 contacts", sorted({(c["a"], c["b"], round(float(c["force"]), 1)) for c in ctx.obs["contacts"]
                                     if (BAN in c["a"] + c["b"]) and float(c["force"]) > 0.05}), flush=True)


def tilt_target(ctx, k, tilt=TILT, rot=0.0):
    """The banana frame wanted for flap k: the upright frame (turned by rot about its own axis first) turned by TILT
    about k's hinge axis (top away from k)."""
    R0 = ctx.blackboard["R0"]
    R0 = FH.rot_about(R0[:, 0], rot) @ R0
    nn = np.cross(R0[:, 0], bdir(R0, FLAP_DEG[k]))
    return FH.rot_about(nn, -tilt) @ R0


def rtilt_to(ctx, k, n=4, hx=None):
    from scipy.spatial.transform import Rotation as Rot
    bb = ctx.blackboard
    p, R = bframe(ctx)
    hx = HX2 if hx is None else hx
    c = bax(p, R, hx)
    W = wrist_now(ctx, "R")
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "R")

    def turn(D, up=0.0, dxy=np.zeros(3)):
        rv = Rot.from_matrix(D).as_rotvec()
        ang = float(np.linalg.norm(rv))
        ax = rv / (ang + 1e-9)
        poses = []
        if k and k in E("PB_HTURN", "b"):
            # as held_to: the turn applied to the ACTUAL wrist about the measured banana, the arm's sag kept as it is
            # (turning the commanded wrist turned the 35-40 mm sag vector too, and the banana landed off the previewed frame)
            qt = Rot.from_matrix(D @ R).as_quat()
            poses = held_to(ctx, "R", c + D @ (p - c) + up * UP + dxy + (p - c) - (p - c), [qt[3], qt[0], qt[1], qt[2]], n, "turn_" + k)
            ch = FH.chain(ctx, "R", poses, [hq] * n, ko)
            return ch, [err_mm(x[1]) for x in ch], ang
        for i in range(1, n + 1):
            Rr = FH.rot_about(ax, ang * i / n)
            poses.append(Pose(c + Rr @ (W.p - c) + i / n * (up * UP + dxy), Rr @ W.R))
        ch = FH.chain(ctx, "R", poses, [hq] * n, ko)
        return ch, [err_mm(x[1]) for x in ch], ang
    if not k and TABS:   # the hold change at a fixed banana pose (an earlier baked chain did it at this pose)
        ch = FH.chain(ctx, "R", held_to(ctx, "R", UNTILT_P, UNTILT_Q, n, "untilt"), [hq] * n, ko)
        print("PB rtilt upright abs errs_mm", [err_mm(x[1]) for x in ch], flush=True)
        return [x[0] for x in ch]
    if not k:
        Rt = bb["R0"]
        if UPV:      # the true vertical (R0 was captured after the stem pull, ~25 deg over), leaned LEAN toward 240 (the cup hold's palm side)
            X = R[:, 0]
            ax = np.cross(X, UP)
            Rt = FH.rot_about(ax / max(np.linalg.norm(ax), 1e-9), math.atan2(np.linalg.norm(ax), float(X @ UP))) @ R
            d = bdir(Rt, 240.0)
            d = d - (d @ UP) * UP
            Rt = FH.rot_about(np.cross(UP, d / np.linalg.norm(d)), LEAN) @ Rt
            bb["R0"] = Rt
        ch, er, ang = turn(Rt @ R.T, up=RUP, dxy=np.array([RDX, RDY, 0.0]))
        print("PB rtilt upright up_m", RUP, "turn_deg", round(math.degrees(ang), 1), "errs_mm", er, flush=True)
        return [x[0] for x in ch]
    # the largest tilt the holding hand reaches and at which the other hand reaches the whole swing; the left hand's
    # heading along k's hinge axis: the better of the two, on the predicted frame
    sh = FK.TipShape.of(ctx, "L", 0.004, 20.0, open_m=float(E("PB_TOP", "0.05")))
    koL = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    best = None
    wd = lambda v: [round(float(x), 2) for x in v]
    print("PB frame", k, "p", wd(p), "X", wd(R[:, 0]), "out_a", wd(bdir(R, 60.0)), "out_b", wd(bdir(R, 180.0)), "out_c", wd(bdir(R, 300.0)), "Rwrist", wd(W.p), flush=True)
    grid = [(float(r), float(v), 0.0, 0.0, 0.0) for r in E("PB_ROTS_" + k, "0,15,25,35" if k == "b" else "0").split(",") for v in E("PB_TILTS", "0").split(",")]
    grid = [tuple(float(v) for v in it.split(",")) for it in E("PB_GRID_" + k, "0,520,-0.05,-0.12,0.05" if k == "c" else "").split(";") if it] or \
        [(g[0], g[1], float(E("PB_DX_" + k, "0")), float(E("PB_DY_" + k, "0")), float(E("PB_DZ_" + k, "0"))) for g in grid]
    if k == "c" and E("PB_CYAW", "1") == "1" and not E("PB_GRID_c", ""):
        # b's rot leaves the banana spun about its axis; c's absolute attitude is tried with the spin taken back by a
        # world yaw (whole, half, none) and a few more yaws: the first one the holding hand reaches with a clean swing
        rb = float(bb.get("rot_b", 0.0))
        g0 = grid[0]
        g0 = tuple(g0[:4]) + (g0[4] + float(E("PB_CDZ", "0")),)   # the c lift, offset (the cup hold sits higher than in an earlier version)
        ys = []
        for y in ((-rb, -0.5 * rb, 0.0, -rb - 15.0, -rb + 15.0, 15.0, -15.0) if not E("PB_CYAWS", "") else [float(v) for v in E("PB_CYAWS", "").split(",")]):
            if all(abs(y - z) > 2.0 for z in ys):
                ys.append(y)
        grid = [(g0[0] + y,) + tuple(g0[1:]) for y in ys]
    angs = [float(v) for v in E("PB_SWA", "0,40,70,100,118").split(",")]
    rfall = None
    for rot, tilt, dx, dy, dz in grid:
        # tilt == 999: a turn of the present frame about the world vertical by rot (the attitude to gravity is kept: the
        # loose flesh, leaning out of the cup on the open strips, stays where it lies)
        if 500.0 <= tilt < 999.0:
            # an ABSOLUTE attitude: the peel axis to the true vertical, leaned (tilt - 500) deg toward PB_CLDIR (the side
            # away from the loose flesh's lean, so the flesh stands near the vertical over the cup), then a world yaw by rot
            Xc = R[:, 0]
            axv = np.cross(Xc, UP)
            # the spin b's rot gave the banana about its own axis taken back first (the c attitude was found at rot_b 0)
            Rs = FH.rot_about(Xc, -math.radians(bb.get("rot_b", 0.0))) @ R if E("PB_UNSPIN", "0") == "1" else R
            Rv = FH.rot_about(axv / max(np.linalg.norm(axv), 1e-9), math.atan2(np.linalg.norm(axv), float(Xc @ UP))) @ Rs
            dl = bdir(Rv, float(E("PB_CLDIR", "240")))
            dl = dl - (dl @ UP) * UP
            Rl = FH.rot_about(np.cross(UP, dl / np.linalg.norm(dl)), math.radians(tilt - 500.0)) @ Rv
            D = FH.rot_about(UP, math.radians(rot)) @ Rl @ R.T
        else:
            D = FH.rot_about(UP, math.radians(rot)) if tilt == 999.0 else tilt_target(ctx, k, math.radians(tilt), math.radians(rot)) @ R.T
        dxy = np.array([dx, dy, dz])
        ch, er, ang = turn(D, dxy=dxy)
        print("PB rtilt", k, "rot", rot, "tilt", tilt, "d", [dx, dy, dz], "turn_deg", round(math.degrees(ang), 1), "errs_mm", er, flush=True)
        if rfall is None or max(er) < rfall[0]:
            rfall = (max(er), ch, (rot, tilt, dx, dy, dz))
        if max(er) > float(E("PB_RTOL", "2.0")):
            continue
        g = fgeo(ctx, k, (c + D @ (p - c) + dxy, D @ R))
        for sg, tin in [(a_, b_) for a_ in ((float(E("PB_SG", "0")),) if E("PB_SG", "0") != "0" else tuple(float(v) for v in E("PB_SGS_" + k, "2" if k == "c" else "1,-1").split(",")))
                        for b_ in [float(v) for v in E("PB_TINS_" + k, "1" if k == "c" else str(TAB_TIN)).split(",")]]:
            a0e = math.radians(float(E("PB_A0EXP_" + k, "42" if k == "b" else "0")))
            if a0e > 0.0:
                # the swing previewed from the strip's EXPECTED re-pinch angle (the hook leaves b at 41-45 deg on every
                # run): the hand's attitude follows the strip by TAB_KAP from a0, so a preview from a0 = 0 understated the
                # wrist turn at the end of the swing (tilt 0 previewed 0.1 mm; the real b swing missed by 110 mm)
                ps = strip_pose(sh, g, a0e, sg, TAB_S + TAB_AX, TAB_OFF, TAB_DEPTH, tin)
                if E("PB_CHPREV", "0") == "1":   # warm-started along the swing, as the swing itself is planned
                    es = [err_mm(x[1]) for x in FH.chain(ctx, "L", [ps(a0e + (A2K(k) - a0e) * i / 7) for i in range(0, 8)], [sh.q(sh.w)] * 8, koL)]
                else:
                    es = [err_mm(FH.solve(ctx, "L", ps(a0e + (A2K(k) - a0e) * i / 7), sh.q(sh.w), koL, restarts=True)) for i in range(0, 8)]
                if E("PB_HPREV", "1") == "1":   # and the hook that opens the strip first (a dev run: rot 15 left it 37 mm out of reach)
                    hqq = sh.q(sh.w + HOOK_AP)
                    hp, hsol, _, _ = lhook_fit(ctx, g, sh, sg, tin, hqq, koL)
                    es += [err_mm(hsol)] + [err_mm(FH.solve(ctx, "L", hp(a), hqq, koL, restarts=True)) for a in (0.5 * AH(k), AH(k) + math.radians(12.0))]
            elif k == "c" and E("PB_CKAPS", ""):
                # the c swing previewed as it is executed: the real pinch station (PB_TS_c), the real end angle (A2K) and
                # the hand roll share kap; each kap of PB_CKAPS (descending) tried at this holder yaw, the largest clean one kept
                es, kps = [], [float(v) for v in E("PB_CKAPS", "").split(",")]
                for kp in kps:
                    ps = strip_pose(sh, g, 0.0, sg, float(E("PB_TS_c", "0.13")) + TAB_AX, float(E("PB_TO_c", str(TAB_OFF))), TAB_DEPTH, tin, kp)
                    es = [err_mm(FH.solve(ctx, "L", ps(A2K(k) * i / 4), sh.q(sh.w), koL, restarts=True)) for i in range(5)]
                    es += [err_mm(FH.solve(ctx, "L", ps(math.radians(float(E("PB_CA0", "20"))), back=TAB_BACK), sh.q(sh.w + sh.open_m), koL, restarts=True))]
                    print("PB cprev rot", rot, "kap", kp, "errs_mm", es, flush=True)
                    if max(es) < 3.0:
                        break
                pen = float(E("PB_CKW", "20")) * (kps[0] - kp)   # mm per unit of kap given up (0.1 kap = 2 mm)
            else:
                ps = strip_pose(sh, g, 0.0, sg, TAB_S, TAB_OFF, TAB_DEPTH, tin)
                es = [err_mm(FH.solve(ctx, "L", ps(math.radians(a)), sh.q(sh.w), koL, restarts=True)) for a in angs]
            print("PB flap", k, "rot", rot, "tilt", tilt, "d", [dx, dy, dz], "sg", sg, "tin", tin, "swing errs_mm", es, "out", wd(g["out"]), "H", wd(g["H"]), flush=True)
            sc_ = max(es) + (pen if (k == "c" and E("PB_CKAPS", "")) else 0.0)
            if best is None or sc_ < best[0] - 1.0:
                best = (sc_, sg, ch, (rot, tilt, dx, dy, dz), tin)
                if k == "c" and E("PB_CKAPS", ""):
                    bb["kapsel_c"] = kp
        if best and best[0] < 3.0 and E("PB_SCANALL_" + k, E("PB_SCANALL", "1" if k == "b" else "0")) != "1":
            break
    ctx.kin.sync(ctx.obs["mj_qpos"])
    if best is None:   # no candidate within RTOL: the holding hand's best one (was a crash)
        best = (999.0, float(E("PB_SGS_" + k, "2" if k == "c" else "1").split(",")[0]), rfall[1], rfall[2], float(E("PB_TINS_" + k, "1" if k == "c" else str(TAB_TIN)).split(",")[0]))
        print("PB flap", k, "no candidate within RTOL; fallback R err", rfall[0], flush=True)
    bb["sg_" + k] = best[1]
    bb["tin_" + k] = best[4]
    bb["rot_" + k] = best[3][0]
    print("PB flap", k, "chosen tilt", best[3], "sg", best[1], "worst_mm", best[0], flush=True)
    ctx.mark(skill="pb", event="rtilt_plan_" + k, worst=best[0], sg=best[1], tilt=best[3])
    return [x[0] for x in best[2]]


def rflesh_up(ctx, n=4):
    """After the c hook, the holder turns the peel about the cup so the loose flesh (leaning out of a's gap) comes
    toward the vertical: the largest share of the full turn that the right arm reaches (the flesh would topple out of
    the cup once c is down otherwise)."""
    p, R = bframe(ctx)
    c = bax(p, R, HX2)
    W = wrist_now(ctx, "R")
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "R")
    f = np.asarray(ctx.scene.obj(FLESH).R, float)[:, 0]
    f = f if f @ R[:, 0] > 0 else -f
    ax = np.cross(f, UP)
    ang = math.atan2(np.linalg.norm(ax), float(f @ UP)) + math.radians(float(E("PB_FUPX", "0")))
    ax = ax / max(np.linalg.norm(ax), 1e-9)
    best = None
    for sh_ in [float(v) for v in E("PB_FUPS", "1.0,0.85,0.7,0.55,0.4").split(",")]:
        poses = []
        for i in range(1, n + 1):
            Rr = FH.rot_about(ax, sh_ * ang * i / n)
            poses.append(Pose(c + Rr @ (W.p - c) + i / n * float(E("PB_FUPZ", "0.0")) * UP, Rr @ W.R))
        ch = FH.chain(ctx, "R", poses, [hq] * n, ko)
        er = [err_mm(x[1]) for x in ch]
        print("PB rflesh_up share", sh_, "turn_deg", round(math.degrees(sh_ * ang), 1), "errs_mm", er, flush=True)
        if max(er) < 3.0:
            best = ch
            break
        if best is None:
            best = ch
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return [x[0] for x in best]


def lhook_geo(ctx, k):
    bb = ctx.blackboard
    key = "lhook_" + k
    if key in bb:
        return bb[key]
    g = fgeo(ctx, k)
    sh = FK.TipShape.of(ctx, "L", 0.004, 20.0, open_m=float(E("PB_TOP", "0.05")))
    sg = float(E("PB_HSG_" + k, "2" if k == "c" else "0")) or bb.get("sg_" + k, -1.0)
    htin = float(E("PB_HTIN_" + k, "1" if k == "c" else "0")) or bb.get("tin_" + k)
    hq = sh.q(sh.w + HOOK_AP)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    ps, sol, low, (s, off, dep) = lhook_fit(ctx, g, sh, sg, htin, hq, ko)
    b = dict(pose=ps, hq=hq, sg=sg, g=g, finger=low, err=err_mm(sol))
    if abs(sg) >= 2.0:
        planned_tips(ctx, "L", FH.arm_q(sol, "L", hq), "hookgeo", k)
    print("PB lhook", k, "finger", low, "s off dep mm", [round(1e3 * v, 1) for v in (s, off, dep)], "err_mm", b["err"], flush=True)
    bb[key] = b
    return b


def lhook_fit(ctx, g, sh, sg, htin, hq, ko):
    """The hooking finger's station fitted on flap geometry g (factored out so the tilt scan can preview it)."""
    s, off, dep = TIP_S, HOOK_OFF, TAB_DEPTH
    for _ in range(2):
        ps = strip_pose(sh, g, 0.0, sg, s, off, dep, htin)
        sol = FH.solve(ctx, "L", ps(0.0), hq, ko, restarts=True)
        pd = pads(ctx, "L", FH.arm_q(sol, "L", hq))
        rel = {d: v - g["H"] for d, v in pd.items()}
        low = min(("index", "middle"), key=lambda d: float(rel[d] @ g["X"]))
        s += TIP_S - float(rel[low] @ g["X"])
        off += (0.008 - R_HINGE) - float(rel[low] @ g["out"])
        if abs(sg) < 2.0:
            dep += -float(rel[low] @ (sg * g["n"]))
    ps = strip_pose(sh, g, 0.0, sg, s, off, dep, htin)
    return ps, sol, low, (s, off, dep)


def lhook_reach(ctx, k):
    b = lhook_geo(ctx, k)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    P0 = b["pose"](0.0, back=TAB_BACK)
    vias = [Pose(P0.p + 0.06 * UP, P0.R), P0, b["pose"](0.0)]
    if k in E("PB_OVER", "x"):
        # the hand comes from the body side and the strip faces away: over the banana's top, not through it
        W = wrist_now(ctx, "L")
        p, R = bframe(ctx)
        fp = np.asarray(ctx.scene.obj(FLESH).pos, float)
        zv = max(float(p[2]), float(fp[2])) + float(E("PB_OVZ", "0.22"))
        vias = [Pose(np.array([W.p[0], W.p[1], zv]), W.R), Pose(np.array([P0.p[0], P0.p[1], zv]), P0.R)] + vias
    ch = FH.chain(ctx, "L", vias, [b["hq"]] * len(vias), ko)
    print("PB lhook reach", k, "errs_mm", [err_mm(x[1]) for x in ch], "wristL0", [round(float(v), 3) for v in wrist_now(ctx, "L").p], "via0", [round(float(v), 3) for v in vias[0].p], "P0", [round(float(v), 3) for v in P0.p], flush=True)
    planned_tips(ctx, "L", ch[-1][0], "hook", k)
    return [x[0] for x in ch]


def lhook_knots(ctx, k, n=4):
    b = lhook_geo(ctx, k)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    A = AH(k) + math.radians(12.0)
    ch = FH.chain(ctx, "L", [b["pose"](A * (i + 1) / n) for i in range(n)], [b["hq"]] * n, ko)
    print("PB lhook swing", k, "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def lhook_off(ctx, k):
    bb_dump(ctx, "hook_" + k)
    ctx.blackboard["hookoff_" + k] = True
    b = lhook_geo(ctx, k)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    W = wrist_now(ctx, "L")
    dv = (float(E("PB_DOFF", "0.07")) * UP) if abs(b["sg"]) >= 2.0 else (-TAB_BACK * b["sg"] * b["g"]["n"])
    ch = FH.chain(ctx, "L", [Pose(W.p + dv, W.R)], [b["hq"]], ko)
    print("PB lhook off", k, "L_deg", round(math.degrees(a_angle(ctx, k)), 1), "U_deg", round(math.degrees(float(ctx.obs["extra"].get(f"{BAN}_{k}U_x", 0.0))), 1),
          "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def bb_dump(ctx, tag):
    """DEV (PB_BBSAVE=<dir>): pickle the blackboard for a snapshot resume (never used in an official run)."""
    d = E("PB_BBSAVE", "")
    if not d:
        return
    import pickle
    out = {}
    for kk, v in ctx.blackboard.items():
        try:
            pickle.dumps(v)
            out[kk] = v
        except Exception:
            pass
    with open(os.path.join(d, f"bb_{tag}.pkl"), "wb") as f:
        pickle.dump(out, f)
    print("PB bb_dump", tag, sorted(out), "skipped", sorted(set(ctx.blackboard) - set(out)), flush=True)


def ltab_off(ctx, k, flag):
    ctx.blackboard[flag] = True
    bb_dump(ctx, "off_" + k)
    b = ltab_geo(ctx, k)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    W = wrist_now(ctx, "L")
    # off the end of the strip along its own line (nothing to drag), then out of its swing plane
    g = fgeo(ctx, k)
    k0 = Pose(W.p + 0.07 * (FH.rot_about(g["n"], a_angle(ctx, k)) @ g["X"]), W.R)
    if abs(b["sg"]) >= 2.0:
        # down mode: slide off the strip sideways (along its hinge axis; the pads are open) and up, the better side
        best = None
        for sgn in (1.0, -1.0):
            ka = Pose(W.p + sgn * 0.05 * g["n"] + 0.01 * UP, W.R)
            kb = Pose(ka.p + 0.06 * UP, W.R)
            ch = FH.chain(ctx, "L", [ka, kb], [hand_cmd(ctx, "L")] * 2, ko)
            e = max(err_mm(x[1]) for x in ch)
            print("PB ltab off c-down side", sgn, "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
            if best is None or e < best[0]:
                best = (e, ch)
        return [x[0] for x in best[1]]
    else:
        k1 = Pose(k0.p - 0.07 * b["sg"] * g["n"], W.R)
    ch = FH.chain(ctx, "L", [k0, k1], [hand_cmd(ctx, "L")] * 2, ko)
    print("PB ltab off", k, "L_deg", round(math.degrees(a_angle(ctx, k)), 1), "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def flap_steps(k, after_L, after_R):
    """Flap k (b / c): the holding hand tilts the banana about k's hinge axis; the other hooks the tab open, then the
    flat re-pinch and the swing (repinch_steps)."""
    eL, eR = EFF("L"), EFF("R")
    x = "_" + k
    op = lambda c: (lambda sh: sh.q(sh.w + sh.open_m))(ltab_geo(c, k)["shape"])
    lup = k == "c" and E("PB_LUP", "1") == "1"
    nohook = k == "c" and E("PB_NOHOOK", "1") == "1"   # the down-mode pinch takes the closed strip directly (no hook / free fall of c)
    pre = []
    if lup:
        # the left hand first rises straight up off the lap (the holder's tilt brings the hanging strip b over
        # the resting left fingers); the holder tilts once the hand is up
        def lup_knots(c):
            W = wrist_now(c, "L")
            c.blackboard["lup_z0" + x] = float(W.p[2])
            ko = FH.keep_outs(c, "L", finger_table_m=0.0, other_arm=False)
            ch = FH.chain(c, "L", [Pose(W.p + np.array([float(E("PB_LUPX", "-0.03")), float(E("PB_LUPY", "-0.04")), float(E("PB_LUPZ", "0.22"))]), W.R)], [hand_cmd(c, "L")], ko)
            print("PB lup errs_mm", [err_mm(q[1]) for q in ch], flush=True)
            return [q[0] for q in ch]
        lup_ok = lambda c: "lup_z0" + x in c.blackboard and float(wrist_now(c, "L").p[2]) > c.blackboard["lup_z0" + x] + float(E("PB_LUPW", "0.12"))
        pre = [Step("L_up" + x, FH.JointPath("L", lup_knots, T=float(E("PB_LUPT", "1.2")), name="L_up" + x), lane="L", after=after_L),
               keep_step("R", "R_pre" + x, after_R, until=lup_ok)]
        after_R = "R_pre" + x
    return pre + [
        Step("R_tilt" + x, FH.JointPath("R", lambda c: rtilt_to(c, k), T=float(E("PB_TT_" + k, "2.5" if k == "c" else str(TILT_T))), efforts=eR, hold_s=0.15, name="R_tilt" + x, stiff=RSTF), lane="R", after=after_R,
             ),
        keep_step("R", "R_keep" + x, "R_tilt" + x, until=lambda c: bool(c.blackboard.get(("hookoff" if (k == "c" and E("PB_FUP", "0") == "1") else "done") + x)), flag="tilted" + x),
        *([] if nohook else [
        Step("L_hook_reach" + x, FH.JointPath("L", lambda c: lhook_reach(c, k), T=float(E("PB_HRT_" + k, "3.0" if k == "c" else "2.0")), name="L_hook_reach" + x), lane="L",
             after=("L_up" + x) if lup else after_L, when=lambda c: bool(c.blackboard.get("tilted" + x))),
        Step("L_hook" + x, FH.JointPath("L", lambda c: lhook_knots(c, k), T=float(E("PB_HT", "1.6")), efforts=eL, name="L_hook" + x,
                                        until=lambda c: a_angle(c, k) > AH(k)), lane="L", after="L_hook_reach" + x),
        Step("L_hook_off" + x, FH.JointPath("L", lambda c: lhook_off(c, k), T=0.6, name="L_hook_off" + x), lane="L", after="L_hook" + x)]),
        *([Step("R_fup" + x, FH.JointPath("R", rflesh_up, T=float(E("PB_FUPT", "2.0")), efforts=eR, hold_s=0.15, name="R_fup" + x, stiff=RSTF), lane="R", after="R_keep" + x),
           keep_step("R", "R_keep_f" + x, "R_fup" + x, until=lambda c: bool(c.blackboard.get("done" + x)), flag="fup" + x)] if (k == "c" and E("PB_FUP", "0") == "1") else []),
        *repinch_steps(k, (("L_up" + x) if lup else after_L) if nohook else ("L_hook_off" + x), ("fup" if (k == "c" and E("PB_FUP", "0") == "1") else "tilted") + x),
        Step("L_tab_open" + x, FK.LazyHandTo("L", op, T=float(E("PB_TOT_" + k, "1.0" if k == "c" else "0.3")), name="L_tab_open" + x), lane="L", after="L_swing" + x),
        Step("L_tab_off" + x, FH.JointPath("L", lambda c: ltab_off(c, k, ("offs" if k == "b" else "done") + x), T=0.9, name="L_tab_off" + x,
                                           stiff=({"L_arm": 1.0} if k == "c" else None)), lane="L", after="L_tab_open" + x),
        # after b the holder waits (at full effort) until the left hand is clear of the strip before it re-orients
        *([keep_step("L", "L_offd" + x, "L_tab_off" + x, until=lambda c: True, flag="done" + x)] if k == "b" else []),
    ]


def shift_steps():
    eL, eR = EFF("L"), EFF("R")
    dig = ("thumb", "index", "middle")
    return [
        Step("L_a_open", FK.LazyHandTo("L", lambda c: (lambda sh: sh.q(sh.w + sh.open_m))(ltab_geo(c, "a")["shape"]), T=0.3, name="L_a_open"), lane="L", after="L_swing"),
        Step("L_a_off", FH.JointPath("L", lambda c: ltab_off(c, "a", "a_off0"), T=0.9, name="L_a_off"), lane="L", after="L_a_open"),
        keep_step("L", "L_a_wait", "L_a_off", until=lambda c: bool(c.blackboard.get("upright2")), flag="a_off2"),
        Step("R_untilt", FH.JointPath("R", lambda c: rtilt_to(c, None, hx=HX), T=TILT_T, efforts=eR, hold_s=0.15, name="R_untilt"), lane="R", after="R_keep2"),
        keep_step("R", "R_keep2b", "R_untilt", until=lambda c: bool(c.blackboard.get("l_st")), flag="upright2"),
        Step("L_st_reach", FH.JointPath("L", lambda c: lsteady_plan(c)["knots"], T=2.0, name="L_st_reach"), lane="L", after="L_a_wait",
             when=lambda c: bool(c.blackboard.get("upright2"))),
        Step("L_st_close", FK.LazyHandTo("L", lambda c: (lambda sh: sh.q(sh.w - sh.over_m))(lsteady_plan(c)["shape"]), T=0.6, efforts=eL, until=lst_touch,
                                         name="L_st_close"), lane="L", after="L_st_reach"),
        Step("L_st_sq", SQ.Squeeze("L", ST_ENTS, dig, target_N=ST_N, hold_s=0.1, drift_mm=25.0, drift_deg=25.0, name="L_st_sq",
                                   on_done=lambda sk, c: (c.blackboard.__setitem__("l_st", True), print("PB lsteady squeeze", sk.reg.summary(), flush=True))),
             lane="L", after="L_st_close"),
        keep_step("L", "L_st_keep", "L_st_sq", until=lambda c: bool(c.blackboard.get("r2"))),
        Step("R_open2", FK.LazyHandTo("R", lambda c: (lambda sh: sh.q(sh.w + sh.open_m))(c.blackboard["rhold"]["shape"]), T=0.4, name="R_open2"), lane="R", after="R_keep2b",
             when=lambda c: rshift_plan(c) is not None),
        Step("R_shift", FH.JointPath("R", lambda c: rshift_plan(c)["knots"], T=float(E("PB_RSHT", "1.5" if RH2RE else "2.0")), name="R_shift", stiff=RSTF), lane="R", after="R_open2"),
        *([Step("R_shift2", FH.JointPath("R", lambda c: rshift_fin(c)["knots"], T=float(E("PB_RSH2T", "0.8")), name="R_shift2", stiff=RSTF), lane="R", after="R_shift")]
          if RH2RE else []),
        Step("R_h2_close", FK.LazyHandTo("R", lambda c: (lambda sh: sh.q(sh.w - sh.over_m))(c.blackboard["rhold"]["shape"]), T=0.8, efforts=eR, until=rh2_touch,
                                         name="R_h2_close"), lane="R", after="R_shift2" if RH2RE else "R_shift"),
        Step("R_h2_sq", SQ.Squeeze("R", HOLD2_ENTS, dig, target_N=HOLD_N, on_done=rh2_done, hold_s=0.1, drift_mm=25.0, drift_deg=25.0, name="R_h2_sq"),
             lane="R", after="R_h2_close"),
        keep_step("R", "R_keep3", "R_h2_sq", until=lambda c: bool(c.blackboard.get("l_free"))),
        Step("L_st_open", FK.LazyHandTo("L", lambda c: (lambda sh: sh.q(sh.w + sh.open_m))(lsteady_plan(c)["shape"]), T=0.4, name="L_st_open"), lane="L", after="L_st_keep"),
        Step("L_st_off", FH.JointPath("L", lambda c: (c.blackboard.__setitem__("l_free", True), [lsteady_plan(c)["pre"]])[1], T=0.7, name="L_st_off"), lane="L",
             after="L_st_open"),
        *flap_steps("b", "L_st_off", "R_keep3"),
        # c (DEV, PB_C=1): the left hand's swing for c is out of reach from every tilt at this hold (worst 381 mm), so by
        # default the right hand keeps the banana after b (a hand whose step has ended relaxes and the banana would drop)
        *(tail_steps("L_offd_b", "R_keep_b") if E("PB_C", "1") == "1" else [keep_step("R", "R_keep_end", "R_keep_b")]),
    ]


def resume_steps(tag):
    """DEV: the chain from a snapshot (dev.py --from) with the pickled blackboard; never part of an official run."""
    if tag == "c":
        return tail_steps(None, None)
    if tag == "stem":     # DEV: from a snapshot after L_open (bb_stem.pkl): the R hold kept, the rest of the chain
        out = [st for st in strip_a_steps(None) if st.name not in ("R_hold_reach", "R_hold_close", "R_hold_sq", "L_open")]
        out = [st for st in out]
        for st in out:
            if st.name in ("R_keep", "L_stem_reach", "L_key_reach"):
                st.after = None
        return out
    if tag == "fl":       # DEV: from a snapshot at the end of strip c (L_tab_off_c), bb_off_c.pkl
        fl = {st.name for st in flap_steps("c", None, None)}
        out = [st for st in tail_steps(None, None) if st.name not in fl]
        nm = {st.name for st in out}
        for st in out:
            if st.after is not None and st.after not in nm:
                st.after = None
        return out
    if tag == "lay":      # DEV: from a snapshot after the flesh is released (R still holds the peel)
        ctx_flag = [Step("R_go", FH.JointPath("R", lambda c: (c.blackboard.__setitem__("fl_open", True), [commanded(c, FH.arm_names(c.info, "R") + FH.hand_names(c.info, "R"))])[1],
                                              T=0.1, efforts=EFF("R"), hold_s=0.05, name="R_go"), lane="R")]
        out = ctx_flag + [st for st in tail_steps(None, None) if st.name in ("R_peel_sq", "R_peel_down", "R_peel_open", "R_peel_out", "R_home", "L_home", "L_pin_reach", "L_pin_down", "L_pin_hold", "L_pin_up",
                                                                 "L_cup_above", "L_cup_down", "L_cup_close", "L_cup_sq", "L_cup_hold", "L_cup_lower", "L_cup_open", "R_beak")]
        nm = {st.name for st in out}
        for st in out:
            if st.after is not None and st.after not in nm:
                st.after = "R_go" if st.lane == "R" else None
            if st.name == "R_peel_sq":
                st.when = None
        return out
    if tag in ("out", "tip"):   # DEV: from a snapshot after the tip (84.9 s: R_peel_out next) or before it (82.4 s)
        keep = ("R_peel_out", "R_home", "L_home") + (("R_peel_open",) if tag == "tip" else ())
        out = [st for st in tail_steps(None, None) if st.name in keep]
        nm = {st.name for st in out}
        for st in out:
            if st.after is not None and st.after not in nm:
                st.after = None
        return out
    if tag == "c2":     # from after the c hook (snapshot after L_hook_off_c)
        drop = {"L_up_c", "R_pre_c", "R_tilt_c", "L_hook_reach_c", "L_hook_c", "L_hook_off_c"}
        st = [s_ for s_ in tail_steps(None, None) if s_.name not in drop]
        for s_ in st:
            if s_.after in drop:
                s_.after = None
        ctx_flag = "tilted_c"
        return st
    raise ValueError(tag)


# ---- the tail: the left hand takes the flesh out of the cup and lays it on the plate; the right hand sets the
# peel down beside the plate; both hands home
FLESH = BAN + "_flesh"
FL_X = float(E("PB_FLX", "0.03"))                 # pinch station on the flesh along the banana's axis (the flesh: -0.087 .. +0.073)
FL_N = float(E("PB_FN", "1.5"))                  # per finger pad (thumb = their sum): the crush item is full up to 8 N summed
FL_OUT = float(E("PB_FOUT", "0.05"))
PEEL_AT = json.loads(E("PB_PEEL", "[0.26, 0.18]"))
from _lib import jointhome as JH  # noqa: E402


def flesh_plan(ctx):
    """Left tip pinch across two opposite flats of the flesh, fingers square to its axis, and the lay-down pose on the
    plate (the flesh horizontal, fingers pointing down): the pair (flats, heading, plate spot, azimuth) with the least IK error."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    bb = ctx.blackboard
    if "flesh" in bb:
        return bb["flesh"]
    p, R = bframe(ctx)
    X = R[:, 0]
    fo = ctx.scene.obj(FLESH)
    if E("PB_FLAX", "1") == "1":
        # the loose flesh leans 35-45 deg in the cup: grasp it on ITS axis (its own frame), lift along its axis
        R = np.asarray(fo.R, float).copy()
        if R[:, 0] @ X < 0:
            R[:, 0] *= -1.0
            R[:, 1] *= -1.0
        X = R[:, 0]
    c0 = np.asarray(fo.pos, float) + (FL_X + 0.007) * X      # the flesh's centre is at x = -0.007 on the banana's axis
    sh = FK.TipShape.of(ctx, "L", 0.031, 20.0)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    q_open, q_w = sh.q(sh.w + sh.open_m), sh.q(sh.w)
    pl = ctx.scene.obj("plate")
    pc = np.asarray(pl.pos, float)
    z_lay = float(ctx.info["constants"]["table"]["z_top"]) + 0.018 + 0.0155 + float(E("PB_LAYZ", "0.004"))
    spl = json.loads(E("PB_SPOTS", "[[-0.03, 0.02]]"))
    FLR = E("PB_FLR", "1") == "1"
    if FLR:
        spl = json.loads(E("PB_FLRS", "[[-0.11, -0.13], [-0.08, -0.13], [-0.05, -0.13], [-0.11, -0.10], [-0.08, -0.10], [-0.05, -0.10], [-0.11, -0.07], [-0.08, -0.07], [-0.05, -0.07]]"))
    spots = [np.array([pc[0] + dx, pc[1] + dy, z_lay]) for dx, dy in spl]
    cands = []
    for deg in [float(v) for v in E("PB_FLATS", "30,90,150,210,270,330").split(",")]:   # PB_FLATS pins the flat
        u_w = bdir(R, deg)
        for sgn in (1.0, -1.0):
            d_w = sgn * np.cross(u_w, X)
            Rw = FH.frame(sh.u, u_w, sh.d, d_w)
            P = Pose(c0 - Rw @ sh.c + float(E("PB_FLD", "0.012")) * d_w, Rw)
            sol = FH.solve(ctx, "L", P, q_open, ko, restarts=True)
            cands.append((err_mm(sol), deg, sgn, P, FH.arm_q(sol, "L", q_open)))
    cands.sort(key=lambda v: v[0])
    print("PB flesh grasp errs", [(v[1], v[2], v[0]) for v in cands], flush=True)
    best = None
    for e0, deg, sgn, P, qP in cands:
        if e0 > 3.0 and best is not None:
            break
        u_w = bdir(R, deg)
        d_w = sgn * np.cross(u_w, X)
        s_ = float(np.sign(X @ np.cross(u_w, d_w)))
        for spot in spots:
            azl = range(0, 360, 30)
            if FLR:      # the flesh's bottom end toward the plate centre (top end outward): az of (spot - pc) +- FLRA
                a0 = math.degrees(math.atan2(spot[1] - pc[1], spot[0] - pc[0]))
                azl = [a0 + da for da in [float(v) for v in E("PB_FLRA", "0,30,60,90,120,150,180,210,240,270,300,330").split(",")]]
            for az, lt in [(a_, t_) for t_ in [float(v) for v in E("PB_LAYT", "0,30,50,70").split(",")] for a_ in azl]:
                Xt = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
                # the fingers may point down AND toward the body's left (lt deg), the flesh still horizontal
                hl = np.array([-0.6, -0.8, 0.0])
                hl = hl - (hl @ Xt) * Xt
                hl = hl / max(np.linalg.norm(hl), 1e-9)
                d_t = math.cos(math.radians(lt)) * (-UP) + math.sin(math.radians(lt)) * hl
                u_t = s_ * np.cross(d_t, Xt)
                Rf = FH.frame(sh.u, u_t, sh.d, d_t)
                Pf = Pose(spot - Rf @ sh.c + float(E("PB_FLD", "0.012")) * d_t, Rf)
                sol = FH.solve(ctx, "L", Pf, q_w, ko, seed=qP, restarts=True)
                e1 = err_mm(sol)
                turn = math.degrees(float(np.linalg.norm(Rot.from_matrix(Rf @ P.R.T).as_rotvec())))
                sc_ = max(e0, e1) + 0.02 * turn
                if FLR:      # the flesh's centre (pinch - FL_X - 14 mm along its axis) must lie on the plate's well
                    com = spot - (FL_X + 0.014) * Xt
                    sc_ += 1e3 * max(0.0, float(np.linalg.norm((com - pc)[:2])) - float(E("PB_FLRR", "0.085")))
                if best is None or sc_ < best[0] - 0.5:
                    best = (sc_, e0, e1, deg, sgn, az, P, Pf, qP, turn, spot)
            if best[2] < 1.0 and best[1] < 1.0 and (not FLR or best[0] - 0.02 * best[9] < 1.0):
                break
        if best[2] < 1.0 and best[1] < 1.0 and (not FLR or best[0] - 0.02 * best[9] < 1.0):
            break
    sc_, e0, e1, deg, sgn, az, P, Pf, qP, turn, spot = best
    print("PB flesh chosen flats", deg, "sgn", sgn, "az", az, "spot", np.round(spot, 3).tolist(), "errs_mm", e0, e1, "turn_deg", round(turn, 1), "score", round(sc_, 1), flush=True)
    d_w = P.R @ sh.d
    pre = Pose(P.p - 0.08 * d_w, P.R)
    out = Pose(P.p + FL_OUT * X, P.R)
    # the carry: wrist attitude by slerp, the pinch centre on a raised line to the spot
    sl = Slerp([0.0, 1.0], Rot.from_matrix(np.stack([P.R, Pf.R])))
    cg0, cg1 = out.p + P.R @ sh.c, Pf.p + Pf.R @ sh.c
    carry = []
    n = 6
    for i in range(1, n + 1):
        u = i / n
        Ri = sl([min(1.0, u * 1.25)]).as_matrix()[0]
        ci = cg0 + u * (cg1 - cg0) + UP * float(E("PB_FARC", "0.05")) * math.sin(math.pi * min(1.0, u * 1.1)) * (1 if u < 0.95 else 0)
        carry.append(Pose(ci - Ri @ sh.c, Ri))
    bb["flesh"] = dict(shape=sh, P=P, pre=pre, out=out, carry=carry, Pf=Pf, qP=qP, ko=ko, X=X.copy())
    ctx.mark(skill="pb", event="flesh_plan", errs=[e0, e1], flats=deg, az=az)
    return bb["flesh"]


def lflesh_reach(ctx):
    b = flesh_plan(ctx)
    sh = b["shape"]
    q_open = sh.q(sh.w + sh.open_m)
    W = wrist_now(ctx, "L")
    best = None
    for hv in [float(v) for v in E("PB_FHVS", E("PB_FHV", "0.10") + ",0.07,0.04,0.13").split(",")]:
        # over the top first (a dev run: the forearm swept the upright flesh out of the cup on the direct path).
        # the first via height whose whole reach solves (a dev run: the 0.10 via above the pre was 68 mm out of reach,
        # the hand came in off its path and the pinch closed on nothing)
        if hv > 0:
            top = max(float(W.p[2]), float(b["pre"].p[2])) + hv
            vias = [Pose(np.array([W.p[0], W.p[1], top]), W.R), Pose(np.array([b["pre"].p[0], b["pre"].p[1], top]), b["pre"].R), b["pre"], b["P"]]
        else:
            vias = [b["pre"], b["P"]]
        ch = FH.chain(ctx, "L", vias, [q_open] * len(vias), b["ko"])
        e = max(err_mm(x[1]) for x in ch)
        print("PB lflesh reach hv", hv, "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
        if best is None or e < best[0] - 1.0:
            best = (e, ch)
        if e < float(E("PB_FHVTOL", "10")):
            break
    return [x[0] for x in best[1]]


def lflesh_touch(ctx):
    F = SQ.pad_forces(ctx, "L", FLESH, ("thumb", "index", "middle"))
    return F["thumb"] >= 0.3 and max(F["index"], F["middle"]) >= 0.3


def hand_on_flesh_N(ctx):
    return round(sum(float(c["force"]) for c in ctx.obs["contacts"] if FLESH in (c["a"], c["b"]) and "Hand" in c["a"] + c["b"]), 1)


def lflesh_done(sk, ctx):
    print("PB lflesh squeeze", sk.reg.summary(), "hand_on_flesh_N", hand_on_flesh_N(ctx), flush=True)


def lflesh_out(ctx):
    b = flesh_plan(ctx)
    hq = hand_cmd(ctx, "L")
    W = wrist_now(ctx, "L")
    ch = FH.chain(ctx, "L", [Pose(W.p + FL_OUT * b["X"], W.R)], [hq], b["ko"])
    print("PB lflesh out errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def lflesh_carry(ctx):
    b = flesh_plan(ctx)
    ctx.blackboard["flesh_out"] = True
    hq = hand_cmd(ctx, "L")
    ch = FH.chain(ctx, "L", b["carry"], [hq] * len(b["carry"]), b["ko"])
    if E("PB_FLEAN", "1") == "1" and max(err_mm(x[1]) for x in ch) > 5.0:
        # the plate is beyond the seated left arm's reach (43 mm short, the flesh slid off the rim in dev runs): a small
        # forward / side lean of the trunk during the carry (leanreach, plan-time search, wedge-free)
        from _lib import leanreach as LR
        r = LR.search(ctx, "L", b["carry"], hq, ko=b["ko"])
        print("PB lflesh lean ok", r["ok"], "deg", r["deg"], "errs_mm", [round(float(e), 1) for e in r["err_mm"]], flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        if max(r["err_mm"]) < max(err_mm(x[1]) for x in ch) - 5.0:
            ctx.blackboard["fl_lean"] = True
            return r["knots"]
    print("PB lflesh carry errs_mm", [err_mm(x[1]) for x in ch], "in_peel", [(c["a"], c["b"]) for c in ctx.obs["contacts"] if FLESH in (c["a"], c["b"]) and BAN in (c["a"] + c["b"]).replace(FLESH, "")][:3],
          "hand_on_flesh_N", hand_on_flesh_N(ctx), flush=True)
    return [x[0] for x in ch]


def rpeel_down(ctx):
    """The right hand carries the peel to the table beside the plate (attitude kept) and lowers its cup onto the top."""
    p, R = bframe(ctx)
    W = wrist_now(ctx, "R")
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "R")
    zt = float(ctx.info["constants"]["table"]["z_top"])
    cup = bax(p, R, -0.0825)
    tgt = np.array([PEEL_AT[0], PEEL_AT[1], zt + float(E("PB_PEELZ", "0.0"))])
    d = tgt - cup
    d[2] = max(d[2], zt + 0.03 - float(W.p[2]))      # the wrist stays above the top
    poses = [Pose(W.p + np.array([0.5 * d[0], 0.5 * d[1], 0.2 * d[2]]), W.R), Pose(W.p + d, W.R)]
    ch = FH.chain(ctx, "R", poses, [hq] * 2, ko)
    print("PB rpeel down cup", np.round(cup, 3).tolist(), "d", np.round(d, 3).tolist(), "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


LAY_AT = json.loads(E("PB_LAYAT", "[0.27, 0.17]"))
PEEL_ENTS = (BAN, BAN + "_aL", BAN + "_aU", BAN + "_bL", BAN + "_bU", BAN + "_cL", BAN + "_cU")


def rpeel_lay(ctx):
    """The right hand lays the peel on its side on the table beside the plate. The axis is turned horizontal (top away
    from the wrist), the hold's palm side (banana az PB_LAYPS, default 240) up, so the strips fall below / beside the cup and
    the cup's side lands on the table; the hand then opens and slides out toward the cup's base (the strips' free ends)."""
    bb = ctx.blackboard
    p, R = bframe(ctx)
    W = wrist_now(ctx, "R")
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "R")
    zt = float(ctx.info["constants"]["table"]["z_top"])
    c0 = bax(p, R, HX2)
    Rrel, prel = R.T @ W.R, R.T @ (W.p - c0)
    d60 = bdir(R, 60.0)
    haz0 = math.degrees(math.atan2(d60[1], d60[0]))
    ct = np.array([LAY_AT[0], LAY_AT[1], zt + float(E("PB_LAYR", "0.022")) + float(E("PB_LAYC", "0.0"))])
    lift = float(E("PB_LAYH", "0.04"))
    n = int(E("PB_LAYN", "4"))
    from scipy.spatial.transform import Rotation as Rot, Slerp
    best = None
    dazs = [float(v) for v in E("PB_LAYDAZ", "0,30,-30,60,-60").split(",")]
    for daz in dazs:
        for ps in [float(v) for v in E("PB_LAYPS", "240").split(",")]:
            haz = math.radians(haz0 + daz)
            dn = math.radians(float(E("PB_LAYDN", "0")))
            X = np.array([math.cos(haz) * math.cos(dn), math.sin(haz) * math.cos(dn), -math.sin(dn)])
            w = np.cross(X, UP); w /= np.linalg.norm(w)
            u = np.cross(w, X)
            a = math.radians(ps)
            e1, e2 = math.cos(a) * u - math.sin(a) * w, math.sin(a) * u + math.cos(a) * w
            Rt = np.column_stack([X, e1, e2])
            sl = Slerp([0.0, 1.0], Rot.from_matrix([R, Rt]))
            poses = []
            for i in range(1, n + 1):
                s_ = i / n
                Ri = sl([s_]).as_matrix()[0]
                ci = c0 + s_ * (ct + lift * UP - c0) + 0.5 * lift * math.sin(math.pi * s_) * UP
                poses.append(Pose(ci + Ri @ prel, Ri @ Rrel))
            poses.append(Pose(ct + Rt @ prel, Rt @ Rrel))
            ch = FH.chain(ctx, "R", poses, [hq] * len(poses), ko)
            errs = [err_mm(x[1]) for x in ch]
            print("PB rpeel lay haz", round(haz0 + daz), "ps", ps, "errs_mm", errs, "wrist_z", round(float((ct + Rt @ prel)[2]), 3), flush=True)
            sc = max(errs)
            if best is None or sc < best[0] - 2.0:
                best = (sc, ch, X)
            if sc < 3.0:
                break
        if best[0] < 3.0:
            break
    bb["lay_X"] = best[2]
    return [x[0] for x in best[1]]


def rpeel_lay2(ctx):
    """Searched peel set-down. Target attitudes: the axis tilted LAY2T deg from up toward 12 azimuths, minimal turn from
    now plus a roll; the cup's lowest point at the table + LAYC2; ranked by one IK solve (+ 0.03 mm/deg of turn), the best
    three get the full chain (slerp + arc, then a vertical landing)."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    bb = ctx.blackboard
    p, R = bframe(ctx)
    W = wrist_now(ctx, "R")
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "R")
    zt = float(ctx.info["constants"]["table"]["z_top"])
    c0 = bax(p, R, HX2)
    Rrel, prel = R.T @ W.R, R.T @ (W.p - c0)
    ring = [np.array([x, 0.021 * math.cos(a), Z_AX + 0.021 * math.sin(a)]) for x in (-0.095, -0.07) for a in np.radians(np.arange(0, 360, 45))]
    cc = np.array([-0.0825, 0.0, Z_AX])
    X0 = R[:, 0]
    cands = []
    for th in [float(v) for v in E("PB_LAY2T", "90,120,150").split(",")]:
        for az in range(0, 360, 30):
            Xt = np.array([math.sin(math.radians(th)) * math.cos(math.radians(az)), math.sin(math.radians(th)) * math.sin(math.radians(az)), math.cos(math.radians(th))])
            ax = np.cross(X0, Xt); sn = float(np.linalg.norm(ax))
            Rm = FH.rot_about(ax / max(sn, 1e-9), math.atan2(sn, float(X0 @ Xt))) if sn > 1e-6 else np.eye(3)
            for dl in [float(v) for v in E("PB_LAY2R", "0,-50,50").split(",")]:
                Rt = FH.rot_about(Xt, math.radians(dl)) @ Rm @ R
                zmin = min(float((Rt @ q)[2]) for q in ring)
                ccw = Rt @ cc
                org = np.array([LAY_AT[0] - ccw[0], LAY_AT[1] - ccw[1], zt + float(E("PB_LAYC2", "0.006")) - zmin])   # world point of the banana frame's origin p
                ct = org + Rt @ np.array([HX2, 0.0, Z_AX])
                Pt = Pose(ct + Rt @ prel, Rt @ Rrel)
                turn = math.degrees(float(np.linalg.norm(Rot.from_matrix(Rt @ R.T).as_rotvec())))
                if turn <= float(E("PB_LAY2MAX", "70")):      # a dev run: a 146 deg turn swung the peel into the lap
                    cands.append((Pt, Rt, ct, th, az, dl, turn))
    sc = []
    for Pt, Rt, ct, th, az, dl, turn in cands:
        sol = FH.solve(ctx, "R", Pt, hq, ko, restarts=False, iters=60)
        sc.append((err_mm(sol) + 0.03 * turn, err_mm(sol), th, az, dl, turn, Pt, Rt, ct))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    sc.sort(key=lambda v: v[0])
    print("PB rpeel lay2 top", [(round(v[0], 1), v[1], v[2], v[3], v[4], round(v[5])) for v in sc[:6]], flush=True)
    lift, n = float(E("PB_LAYH", "0.04")), int(E("PB_LAYN", "4"))
    best = None
    for v in sc[:3]:
        _, e, th, az, dl, turn, Pt, Rt, ct = v
        sl = Slerp([0.0, 1.0], Rot.from_matrix([R, Rt]))
        poses = []
        for i in range(1, n + 1):
            s_ = i / n
            Ri = sl([s_]).as_matrix()[0]
            ci = c0 + s_ * (ct + lift * UP - c0) + 0.5 * lift * math.sin(math.pi * s_) * UP
            poses.append(Pose(ci + Ri @ prel, Ri @ Rrel))
        poses.append(Pt)
        ch = FH.chain(ctx, "R", poses, [hq] * len(poses), ko)
        errs = [err_mm(x[1]) for x in ch]
        print("PB rpeel lay2 chain th", th, "az", az, "roll", dl, "turn", round(turn), "errs_mm", errs, flush=True)
        if best is None or max(errs) < best[0]:
            best = (max(errs), ch, Rt)
    bb["lay_X"] = -(best[2] @ np.array([-1.0, 0.0, 0.0]))      # retreat: lay_retreat goes along -lay_X (toward the cup's base side)
    bb["lay_X"] = best[2][:, 0]
    return [x[0] for x in best[1]]


TENT_AT = json.loads(E("PB_TENTAT", "[0.30, 0.16]"))
AIR = float(E("PB_AIR", "0"))


def peel_low(ctx):
    """The lowest world z of the peel's strip collision geoms (bodies BAN_<k><L|U>), from the measured state."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); mujoco.mj_kinematics(k.m, k.d)
    bids = {k.m.body(n).id for n in PEEL_ENTS[1:]}
    z = 9.0
    for g in range(k.m.ngeom):
        if k.m.geom_bodyid[g] not in bids or (k.m.geom_contype[g] + k.m.geom_conaffinity[g]) == 0:
            continue
        Rg = k.d.geom_xmat[g].reshape(3, 3); c = k.d.geom_xpos[g] + Rg @ k.m.geom_aabb[g][:3]; h = np.abs(Rg) @ k.m.geom_aabb[g][3:]
        z = min(z, float((c - h)[2]))
    k.sync(ctx.obs["mj_qpos"])
    return z


def rpeel_tent(ctx):
    """The right hand carries the peel upright (attitude kept, cup up, strips hanging round the hand) to beside the
    plate with the strips' ends on the table (a tent), then lowers PB_TPRESS so the strips carry the peel; the hand then
    opens and slides out back along the forearm (R_home's retreat)."""
    p, R = bframe(ctx)
    W = wrist_now(ctx, "R")
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "R")
    cup = bax(p, R, -0.0825)
    d = np.array([TENT_AT[0] - cup[0], TENT_AT[1] - cup[1], 0.0])
    lift, press = float(E("PB_TLIFT", "0.035")), float(E("PB_TPRESS", "0.005"))
    # a horizontal move with the strips on the table drags them and turns the peel ~100 deg about the tip
    # pinch's axis: lift clear first, move, then lower straight down
    dz = -press
    if E("PB_TENTZ", "0") == "1":     # lower to the strips' MEASURED lowest point (the hold height varies run to run)
        zt = float(ctx.info["constants"]["table"]["z_top"])
        zlow = peel_low(ctx)
        dz = min(0.0, max(-float(E("PB_TZMAX", "0.06")), zt - zlow)) - press   # strips below the top (hanging off the edge): no rise
        print("PB rpeel tent zlow_mm above top", round(1e3 * (zlow - zt), 1), "dz_mm", round(1e3 * dz, 1), flush=True)
    d[0] += float(E("PB_TDX", "0")); d[1] += float(E("PB_TDY", "0"))
    poses = [Pose(W.p + 0.7 * lift * UP, W.R), Pose(W.p + 0.5 * d + lift * UP, W.R), Pose(W.p + d + lift * UP, W.R),
             Pose(W.p + d + dz * UP, W.R)]
    if AIR > 0:     # the peel stays in the air (strips' ends AIR above the table) for the hand-over to the left hand
        poses = [Pose(W.p + 0.7 * AIR * UP, W.R), Pose(W.p + 0.5 * d + AIR * UP, W.R), Pose(W.p + d + AIR * UP, W.R)]
        ctx.blackboard["cup_top_goal"] = float(cup_box(ctx)[1][2]) + AIR
    ch = FH.chain(ctx, "R", poses, [hq] * len(poses), ko)
    print("PB rpeel tent cup", np.round(cup, 3).tolist(), "wrist", np.round(W.p, 3).tolist(), "d", np.round(d, 3).tolist(),
          "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def rpeel_tip(ctx):
    """With the strips' ends on the table, the right forearm pronates PB_TPRO deg (palm up -> side) while the hand
    opens: the cup tips off the fingertips and the peel lies down on the table (a human 'tip it out' release)."""
    an = FH.arm_names(ctx.info, "R"); hn = FH.hand_names(ctx.info, "R")
    q0 = commanded(ctx, an + hn)
    jn = list(ctx.info["joint_names"]); jr = ctx.info["joint_ranges"]
    lo, hi = jr[jn.index("R_forearm_pron")]
    qo = FK.TipShape.of(ctx, "R", 0.039, 20.0)
    qo = qo.q(qo.w + qo.open_m)
    k = []
    for u in (0.5, 1.0):
        q = dict(q0)
        q["R_forearm_pron"] = float(np.clip(q0["R_forearm_pron"] + u * math.radians(float(E("PB_TPRO", "80"))), lo + 0.02, hi - 0.02))
        q["R_wrist_flex"] = q0["R_wrist_flex"] + u * math.radians(float(E("PB_TWF", "0")))
        for n in hn:
            if n in qo:
                q[n] = q0[n] + min(1.0, 2.0 * u) * (qo[n] - q0[n])
        k.append(q)
    print("PB rpeel tip pron_deg", round(math.degrees(q0["R_forearm_pron"]), 1), "->", round(math.degrees(k[-1]["R_forearm_pron"]), 1), flush=True)
    return k


def rpeel_out(ctx):
    """After the tip, the open hand slides out of the peel's tent back along the forearm (horizontal component),
    low over the table, attitude kept, fingers as left by the tip: it leaves through the gap the forearm came in by."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    W = k.wrist("R"); fa = np.array(k.d.xpos[k.m.body("RightForeArm").id], float)
    mt = np.array(k.d.xpos[k.m.body("RightHandMiddle4").id], float)
    k.sync(ctx.obs["mj_qpos"])
    d = fa - np.asarray(W.p, float); d[2] = 0.0; d /= max(np.linalg.norm(d), 1e-9)
    dh = np.asarray(W.p, float) - mt; dh[2] = 0.0; dh /= max(np.linalg.norm(dh), 1e-9)
    if E("PB_OUTDIR", "[1, 0, 0]") == "hand":       # back along the hand's long axis (the fingers slide out the way they point)
        d = dh
    elif E("PB_OUTDIR", "[1, 0, 0]").startswith("["):   # a world direction (normalised here)
        d = np.array(json.loads(E("PB_OUTDIR", "[1, 0, 0]")), float); d /= max(np.linalg.norm(d), 1e-9)
    m, dz = float(E("PB_OUTM", "0.12")), float(E("PB_OUTZ", "0.0"))
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "R")
    ctx.blackboard["r_out0"] = wrist_meas(ctx, "R")
    dn = float(E("PB_OUTDN", "0.0"))                # lower first (out of the hanging strips' curtain), then back
    p0 = np.asarray(W.p, float) - dn * UP
    poses = ([Pose(np.asarray(W.p, float) - 0.5 * dn * UP, W.R), Pose(p0, W.R)] if dn > 0 else []) + [Pose(p0 + u * (m * d + dz * UP), W.R) for u in (0.35, 0.7, 1.0)]
    ch = FH.chain(ctx, "R", poses, [hq] * len(poses), ko)
    print("PB rpeel out wrist", np.round(W.p, 3).tolist(), "d", np.round(d, 2).tolist(), "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def _cgeoms(m, pred):
    return [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and pred(m.body(m.geom_bodyid[g]).name)]


def path_clear(ctx, q0, knots, hg, pg, n=6):
    """The smallest distance (m) between the geoms hg (the moving hand / forearm) and pg (the standing peel) along
    the joint path q0 -> knots (piecewise linear), the peel as measured now (it stands still)."""
    import mujoco
    k = ctx.kin
    Q = [q0] + list(knots)
    best = 1.0
    for i in range(len(Q) - 1):
        for s_ in np.linspace(0.0, 1.0, n + 1)[1:]:
            q = {nm: (1 - s_) * Q[i][nm] + s_ * Q[i + 1][nm] for nm in Q[i + 1]}
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q)
            mujoco.mj_kinematics(k.m, k.d)
            for g1 in hg:
                for g2 in pg:
                    best = min(best, float(mujoco.mj_geomDistance(k.m, k.d, g1, g2, 0.05, None)))
    k.sync(ctx.obs["mj_qpos"])
    return best


def rpeel_out2(ctx):
    """The exit from the standing peel, planned for clearance: candidate straight moves of the open hand (attitude
    kept) in 12 azimuths x 3 elevations (after an optional small drop); each is solved by IK and scored by the smallest
    distance of the right hand / forearm to any peel body along the joint path; the clearest feasible one is taken."""
    import mujoco
    k = ctx.kin
    W = wrist_now(ctx, "R")
    k.sync(ctx.obs["mj_qpos"])
    m_ = k.m
    wp = np.asarray(W.p, float)
    hg = [g for g in _cgeoms(m_, lambda nm: nm.startswith("RightHand") or nm == "RightForeArm")]
    pg = [g for g in _cgeoms(m_, lambda nm: nm == BAN or (nm.startswith(BAN + "_") and nm != FLESH))]
    pg = [g for g in pg if np.linalg.norm(k.d.geom_xpos[g] - wp) < 0.30]
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "R")
    an = FH.arm_names(ctx.info, "R")
    q0 = commanded(ctx, an + FH.hand_names(ctx.info, "R"))
    c0 = path_clear(ctx, q0, [q0], hg, pg, n=1)
    mlen, drop = float(E("PB_O2M", "0.18")), float(E("PB_O2DROP", "0.0"))
    els = [float(v) for v in E("PB_O2EL", "0,20,-15").split(",")]
    res = []
    for az in range(0, 360, int(E("PB_O2DAZ", "30"))):
        for el in els:
            d = np.array([math.cos(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(el))])
            p0 = wp - drop * UP
            poses = ([Pose(p0, W.R)] if drop > 0 else []) + [Pose(p0 + u * mlen * d, W.R) for u in (0.34, 0.67, 1.0)]
            ch = FH.chain(ctx, "R", poses, [hq] * len(poses), ko)
            e = max(err_mm(x[1]) for x in ch)
            if e > float(E("PB_O2ERR", "8")):
                continue
            cl = path_clear(ctx, q0, [x[0] for x in ch], hg, pg)
            if E("PB_O2SC", "min") == "away":     # a touching start (the peel leans on the fingers): never closer than
                ce = path_clear(ctx, ch[-1][0], [ch[-1][0]], hg, pg, n=1)     # the start - 2 mm, then the clearest end
                res.append((float(cl >= c0 - 0.002) + ce, -d[1], az, el, e, [x[0] for x in ch]))
                continue
            res.append((cl, -d[1], az, el, e, [x[0] for x in ch]))
    if not res:
        print("PB rpeel out2: no feasible candidate, plain exit", flush=True)
        return rpeel_out(ctx)
    res.sort(key=lambda r: (round(r[0], 3), r[1]), reverse=True)
    print("PB rpeel out2 clear0_mm", round(1e3 * c0, 1), "best", [(r[2], r[3], round(1e3 * r[0], 1), r[4]) for r in res[:6]], flush=True)
    ctx.blackboard["r_out0"] = wrist_meas(ctx, "R")
    return res[0][5]


def cup_box(ctx):
    """World AABB of the peel cup's collision geoms (body BAN), from the measured state."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); mujoco.mj_kinematics(k.m, k.d)
    bid = k.m.body(BAN).id; pts = []
    for g in range(k.m.ngeom):
        if k.m.geom_bodyid[g] != bid or (k.m.geom_contype[g] + k.m.geom_conaffinity[g]) == 0:
            continue
        Rg = k.d.geom_xmat[g].reshape(3, 3); c = k.d.geom_xpos[g] + Rg @ k.m.geom_aabb[g][:3]; h = np.abs(Rg) @ k.m.geom_aabb[g][3:]
        pts += [c - h, c + h]
    k.sync(ctx.obs["mj_qpos"])
    P = np.array(pts)
    return P.min(0), P.max(0)


def lpin(ctx, dz):
    """The free left hand's flat palm (palm down, fingers pointing away from the left shoulder) over the peel's
    cup, the palm centre dz above the cup's top: the other hand holds the peel down while the right hand slides out."""
    lo, hi = cup_box(ctx)
    tgt = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), hi[2] + dz])
    tgt[:2] += np.array(json.loads(E("PB_PINXY", "[0, 0]")), float)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    W = k.wrist("L"); mt = np.array(k.d.xpos[k.m.body("LeftHandMiddle4").id], float); sh = np.array(k.d.xpos[k.m.body("LeftArm").id], float)
    k.sync(ctx.obs["mj_qpos"])
    Rn = np.asarray(W.R, float); zl = np.array([0.0, 0.0, 1.0])
    v = Rn.T @ (mt - np.asarray(W.p, float)); fl = v - (v @ zl) * zl; fl /= np.linalg.norm(fl)
    df = tgt - sh; df[2] = 0.0; df /= np.linalg.norm(df)
    yaw = math.radians(float(E("PB_PINYAW", "0"))); cz, sz = math.cos(yaw), math.sin(yaw)
    df = np.array([cz * df[0] - sz * df[1], sz * df[0] + cz * df[1], 0.0])
    Bl = np.stack([fl, np.cross(zl, fl), zl], 1); Bw = np.stack([df, np.cross(UP, df), UP], 1)
    Rt = Bw @ Bl.T
    palm_l = 0.42 * (Rn.T @ (mt - np.asarray(W.p, float))) - 0.012 * zl
    pw = tgt - Rt @ palm_l
    ko = FH.keep_outs(ctx, "L", other_arm=False)
    hq = hand_cmd(ctx, "L")
    ch = FH.chain(ctx, "L", [Pose(pw, Rt)], [hq], ko)
    print("PB lpin dz", dz, "cup_top", np.round(tgt, 3).tolist(), "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def lhold(ctx):
    return [commanded(ctx, FH.arm_names(ctx.info, "L") + FH.hand_names(ctx.info, "L"))]


PEEL_ALL = Ents((BAN,) + tuple(f"{BAN}_{k}{u}" for k in "abc" for u in "LU"))


def cup_shape(ctx):
    return FK.TipShape.of(ctx, "L", float(E("PB_CW", "0.042")), 20.0, open_m=float(E("PB_COPEN", "0.03")))


def lcup(ctx, stage):
    """HAND-OVER: the free left hand takes the standing peel by its cup from above (a top tip pinch: thumb on one
    side face, index + middle on the other, the tips PB_CDZ under the cup's top) so the right hand can open and slide
    out without dragging it; the left hand then opens and lifts straight off (JointHome retreat up)."""
    sh = cup_shape(ctx)
    lo, hi = cup_box(ctx)
    if stage == "above":                        # the peel is still moving: aim over its planned spot, high
        c = np.array(TENT_AT, float); up = float(E("PB_CUP", "0.07"))
        top = ctx.blackboard.get("cup_top_goal", hi[2] - float(E("PB_TPRESS", "0.005")))   # the air carry stores its goal
    else:
        c = 0.5 * (lo[:2] + hi[:2]); top = hi[2]; up = 0.0
    z = top - float(E("PB_CDZ", "0.018")) + up
    ko = FH.keep_outs(ctx, "L", other_arm=False)
    hq = sh.q(sh.w + sh.open_m)
    best = None
    for az in [float(v) for v in E("PB_CAZ", "90,60,120,30,150").split(",")]:
        u = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
        P = sh.wrist(c, z, u, clear=0.0)
        poses = [P]
        if stage == "above":
            W = wrist_now(ctx, "L")
            vp = 0.5 * (np.asarray(W.p, float) + P.p); vp[2] = max(float(W.p[2]), float(P.p[2])) + 0.03
            poses = [Pose(vp, P.R), P]
        ch = FH.chain(ctx, "L", poses, [hq] * len(poses), ko)
        e = max(err_mm(x[1]) for x in ch)
        if best is None or e < best[0]:
            best = (e, az, ch)
        if e < 3.0:
            break
    ctx.blackboard["cup_az"] = best[1]
    print("PB lcup", stage, "c", np.round(c, 3).tolist(), "z", round(z, 3), "az", best[1], "errs_mm", [err_mm(x[1]) for x in best[2]], flush=True)
    return [x[0] for x in best[2]]


def lshift(ctx, dz):
    """The left hand moves straight up / down by dz, attitude and (squeezed) hand command kept."""
    W = wrist_now(ctx, "L")
    ko = FH.keep_outs(ctx, "L", other_arm=False)
    hq = hand_cmd(ctx, "L")
    ch = FH.chain(ctx, "L", [Pose(np.asarray(W.p, float) + dz * UP, W.R)], [hq], ko)
    print("PB lshift", dz, "errs_mm", [err_mm(x[1]) for x in ch], flush=True)
    return [x[0] for x in ch]


def lcup_touch(ctx):
    F = SQ.pad_forces(ctx, "L", PEEL_ALL, ("thumb", "index", "middle"))
    return F["thumb"] >= 0.3 and max(F["index"], F["middle"]) >= 0.3


def wrist_meas(ctx, side):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    return np.asarray(k.wrist(side).p, float).copy()


def r_out(ctx):
    """The right hand is out of the peel's strips: its measured wrist has moved PB_ROUTD horizontally since the exit began."""
    if ctx.blackboard.get("r_out"):
        return True
    p0 = ctx.blackboard.get("r_out0")
    if p0 is None:
        return False
    d = wrist_meas(ctx, "R") - p0
    if float(np.hypot(d[0], d[1])) >= float(E("PB_ROUTD", "0.08")):
        ctx.blackboard["r_out"] = True
        print("PB r_out t", round(ctx.t, 2), flush=True)
    return bool(ctx.blackboard.get("r_out"))


def lay_retreat(ctx):
    X = ctx.blackboard.get("lay_X")
    if X is None:
        return "palm"
    v = -np.asarray(X, float) + float(E("PB_LAYRU", "0.4")) * UP
    return v / np.linalg.norm(v)


PIN = E("PB_PIN", "0") == "1"
HAND = E("PB_HAND", "0") == "1"        # hand-over in the air (the left hand takes the cup from above, the right exits down)
LSTF = {"L_arm": 1.0}


def tail_steps(after_L, after_R):
    eL, eR = EFF("L"), EFF("R")
    dig = ("thumb", "index", "middle")
    fsh = lambda c: flesh_plan(c)["shape"]
    st = flap_steps("c", after_L, after_R)
    if E("PB_TAIL", "1") != "1":
        return st + [keep_step("R", "R_keep_end", "R_keep_c")]
    return st + [
        keep_step("R", "R_keep_c2", "R_keep_f_c" if E("PB_FUP", "0") == "1" else "R_keep_c", until=lambda c: bool(c.blackboard.get("fl_open" if E("PB_LAY", "1") == "1" else "flesh_out"))),
        Step("L_fl_reach", FH.JointPath("L", lflesh_reach, T=float(E("PB_FRT", "2.0")), name="L_fl_reach"), lane="L", after="L_tab_off_c"),
        Step("L_fl_close", FK.LazyHandTo("L", lambda c: (lambda sh: sh.q(sh.w - sh.over_m))(fsh(c)), T=0.6, efforts=eL, until=lflesh_touch, name="L_fl_close"),
             lane="L", after="L_fl_reach"),
        Step("L_fl_sq", SQ.Squeeze("L", FLESH, dig, target_N=FL_N, hold_s=0.1, on_done=lflesh_done, drift_mm=25.0, drift_deg=25.0, name="L_fl_sq"), lane="L", after="L_fl_close"),
        Step("L_fl_out", FH.JointPath("L", lflesh_out, T=1.0, efforts=eL, hold_s=0.25, name="L_fl_out"), lane="L", after="L_fl_sq"),
        Step("L_fl_carry", FH.JointPath("L", lflesh_carry, T=float(E("PB_FCT", "4.0")), efforts=eL, hold_s=0.2, name="L_fl_carry"), lane="L", after="L_fl_out"),
        Step("L_fl_open", FK.LazyHandTo("L", lambda c: (c.blackboard.__setitem__("fl_open", True), (lambda sh: sh.q(sh.w + sh.open_m))(fsh(c)))[1], T=0.4, name="L_fl_open"), lane="L", after="L_fl_carry"),
        Step("L_home", JH.JointHome("L", retreat="up", retreat_m=float(E("PB_LRETM", "0.06")), retreat_T=float(E("PB_LRETT", "0.4")), trunk=E("PB_FLEAN", "1") == "1" and E("PB_LHTR", "0") == "1", scene=("plate", FLESH) + (PEEL_ENTS if E("PB_LHSC", "0") == "1" else (BAN,) if HAND else ())), lane="L", after=("L_cup_open" if HAND else "L_pin_up" if PIN else E("PB_LHAFT", "R_peel_down") if E("PB_TENT", "1") == "1" else "L_fl_open")),   # the L home swept the held peel out of the R hand
        *([Step("R_peel_down", FH.JointPath("R", rpeel_tent, T=float(E("PB_TDT", "3.0")), efforts=eR, hold_s=0.15, name="R_peel_down", stiff=RSTF), lane="R",
                after="R_keep_c2")] if E("PB_TENT", "1") == "1" else
          [Step("R_peel_sq", SQ.Squeeze("R", BAN, dig, target_N=float(E("PB_RSQN", "5")), hold_s=0.1, drift_mm=25.0, drift_deg=25.0, name="R_peel_sq"), lane="R",
                after="R_keep_c2", when=(lambda c: bool(c.blackboard.get("fl_open")) and E("PB_LAYW", "1") != "never") if E("PB_LAYW", "1") != "0" else None),
           Step("R_peel_down", FH.JointPath("R", rpeel_lay2 if E("PB_LAY2", "1") == "1" else rpeel_lay, T=float(E("PB_LDT", "3.0")), efforts=eR, hold_s=0.15, name="R_peel_down", stiff=RSTF), lane="R",
                after="R_peel_sq")] if E("PB_LAY", "1") == "1" else
          [Step("R_peel_down", FH.JointPath("R", rpeel_down, T=float(E("PB_PDT", "2.0")), efforts=eR, hold_s=0.1, name="R_peel_down", stiff=RSTF), lane="R", after="R_keep_c2")]),
        *([Step("L_cup_above", FH.JointPath("L", lambda c: lcup(c, "above"), T=float(E("PB_CAT", "2.0")), efforts=EFF("L"), hold_s=0.05, name="L_cup_above", stiff=LSTF), lane="L", after="L_fl_open"),
           Step("L_cup_down", FH.JointPath("L", lambda c: lcup(c, "down"), T=float(E("PB_CDT", "0.6")), hold_s=0.05, name="L_cup_down", stiff=LSTF), lane="L", after="R_peel_down"),
           Step("L_cup_close", FK.LazyHandTo("L", lambda c: (lambda sh: sh.q(sh.w - sh.over_m))(cup_shape(c)), T=0.4, efforts=EFF("L"), until=lcup_touch, name="L_cup_close"), lane="L", after="L_cup_down"),
           Step("L_cup_sq", SQ.Squeeze("L", PEEL_ALL, ("thumb", "index", "middle"), target_N=float(E("PB_CN", "8")), hold_s=0.1, drift_mm=25.0, drift_deg=25.0, name="L_cup_sq"), lane="L", after="L_cup_close"),
           Step("L_cup_hold", FH.JointPath("L", lhold, T=float(E("PB_LHT", "4.0")), hold_s=0.0, name="L_cup_hold", stiff=LSTF, until=r_out), lane="L", after="L_cup_sq"),
           Step("L_cup_lower", FH.JointPath("L", lambda c: lshift(c, -AIR - float(E("PB_CLOW", "0.01"))), T=float(E("PB_CLT", "0.6")), hold_s=0.05, name="L_cup_lower", stiff=LSTF), lane="L", after="L_cup_hold"),
           Step("L_cup_open", FK.LazyHandTo("L", lambda c: (lambda sh: sh.q(sh.w + sh.open_m))(cup_shape(c)), T=0.3, name="L_cup_open"), lane="L", after="L_cup_lower"),
           Step("R_peel_open", FK.LazyHandTo("R", lambda c: (lambda sh: sh.q(sh.w + sh.open_m))(FK.TipShape.of(c, "R", 0.039, 20.0)), T=0.4, name="R_peel_open"), lane="R",
                after="L_cup_sq"),
           Step("R_beak", FK.LazyHandTo("R", lambda c: (lambda sh: sh.q(sh.w - sh.over_m))(FK.TipShape.of(c, "R", 0.039, 20.0)), T=0.3, name="R_beak"), lane="R",
                after="R_peel_open")] if HAND else []),
        *([] if HAND else [
        Step("R_peel_open", FH.JointPath("R", rpeel_tip, T=float(E("PB_TIPT", "2.4")), hold_s=0.1, name="R_peel_open", stiff=RSTF), lane="R",
             after="R_peel_down") if E("PB_TIP", "1") == "1" else
        Step("R_peel_open", FK.LazyHandTo("R", lambda c: (lambda sh: sh.q(sh.w + sh.open_m))(FK.TipShape.of(c, "R", 0.039, 20.0)), T=0.4, name="R_peel_open"), lane="R",
             after="R_peel_down")]),
        *([Step("R_peel_out", FH.JointPath("R", rpeel_out2 if E("PB_OUT2", "1") == "1" else rpeel_out, T=float(E("PB_OUTT", "1.2")), hold_s=0.05, name="R_peel_out", stiff=RSTF), lane="R",
                after="R_beak" if HAND else "L_pin_down" if PIN else "R_peel_open")] if E("PB_OUT", "1") == "1" else []),
        *([Step("L_pin_reach", FH.JointPath("L", lambda c: lpin(c, float(E("PB_PINUP", "0.03"))), T=float(E("PB_PINT", "1.6")), hold_s=0.05, name="L_pin_reach", stiff=LSTF), lane="L", after="R_peel_down"),
           Step("L_pin_down", FH.JointPath("L", lambda c: lpin(c, -float(E("PB_PINDZ", "0.008"))), T=0.6, hold_s=0.1, name="L_pin_down", stiff=LSTF), lane="L", after="R_peel_open"),
           Step("L_pin_hold", FH.JointPath("L", lhold, T=float(E("PB_OUTT", "1.2")) + 0.2, hold_s=0.0, name="L_pin_hold", stiff=LSTF), lane="L", after="L_pin_down"),
           Step("L_pin_up", FH.JointPath("L", lambda c: lpin(c, 0.05), T=0.6, hold_s=0.05, name="L_pin_up", stiff=LSTF), lane="L", after="R_peel_out")] if PIN else []),
        Step("R_home", JH.JointHome("R", retreat=(lambda v: json.loads(v) if v.startswith("[") else v)(E("PB_TRET", "up")), retreat_m=float(E("PB_TRETM", "0")), retreat_T=float(E("PB_RRETT", "1.0")),
                                     trunk=E("PB_RHTR", "1") == "1", trunk_rate=float(E("PB_TRATE", "20")), scene=("plate",) + (PEEL_ENTS if E("PB_RHSC", "1") == "1" else (BAN,))), lane="R", after="R_peel_out" if E("PB_OUT", "1") == "1" else "R_peel_open") if E("PB_TENT", "1") == "1" else
        Step("R_home", JH.JointHome("R", retreat=(lay_retreat if E("PB_LAY", "1") == "1" else (lambda v: json.loads(v) if v.startswith("[") else v)(E("PB_RRET", "palm"))),
                                     retreat_m=float(E("PB_RRETM", "0.10" if E("PB_LAY", "1") == "1" else "0.07")), retreat_T=float(E("PB_RRETT", "1.0")), scene=("plate", BAN)), lane="R", after="R_peel_open"),
    ]


# ---- key pinch on the stem (NOT used: measured at plan time, the index's middle phalanx lies along the stem and
# its DIP / pad end 75 / 58 mm up the axis, 12 mm out: inside the banana's top (77 mm, radius 21 mm)): thumb pad behind the stem (its inner side), the index's middle phalanx on its
# outer side, the forearm along flap a's hinge axis: the snap and the swing are a forearm roll about the cup rim
from _lib import keypinch as KP  # noqa: E402

K_T = 0.009
K_X = float(E("PB_KX", "0.093"))
K_ALONG = float(E("PB_KAL", "0.6"))
K_OB = float(E("PB_KOB", "0"))
K_N = float(E("PB_KN", "12"))
K_CO = math.radians(float(E("PB_KCO", "75")))      # the hand co-rotates with the strip up to here, then only follows the arc
K_OPEN = float(E("PB_KOP", "0.024"))
K_UP = float(E("PB_KUP", "0.045"))


def lkey_geo(ctx):
    bb = ctx.blackboard
    if "lkey" in bb:
        return bb["lkey"]
    p, R = bframe(ctx)
    X, out = R[:, 0], bdir(R, 60.0)
    n = np.cross(X, out)
    H = bax(p, R, X_RIM) + R_HINGE * out
    ks = KP.KeyShape.of(ctx, "L", phalanx=E("PB_KPH", "middle"), along=K_ALONG, oblique_deg=K_OB)
    S0 = bax(p, R, K_X)
    P0 = ks.wrist(S0, out, n, K_T)

    def pose(alpha):
        a0 = min(alpha, K_CO)
        P = KP.roll_pose(P0, H, n, math.degrees(a0))
        if alpha > a0:
            sh = FH.rot_about(n, alpha) @ (S0 - H) - FH.rot_about(n, a0) @ (S0 - H)
            P = Pose(P.p + sh, P.R)
        return P
    b = dict(ks=ks, P0=P0, pose=pose, X=X, out=out, n=n, H=H)
    bb["lkey"] = b
    return b


def lkey_reach(ctx):
    if E("PB_SCAN", "0") == "2":
        key_scan(ctx)
    b = lkey_geo(ctx)
    ks = b["ks"]
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    W = wrist_now(ctx, "L")
    hq0 = hand_cmd(ctx, "L")
    hq = ks.q(K_OPEN)
    P = b["P0"]
    k0 = Pose(W.p + 0.07 * b["out"] + 0.02 * UP, W.R)
    k1 = Pose(k0.p + 0.07 * UP, W.R)
    pre = Pose(P.p + K_UP * b["X"], P.R)
    ch = FH.chain(ctx, "L", [k0, k1, pre, P], [hq0, hq, hq, hq], ko)
    errs = [err_mm(x[1]) for x in ch]
    print("PB lkey reach errs_mm", errs, "report", {k: v for k, v in ks.report(K_T).items() if not isinstance(v, tuple)}, flush=True)
    ctx.mark(skill="pb", event="lkey_plan", errs=errs)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ch[-1][0]); k._fk()
    p_, R_ = bframe(ctx)
    o = {}
    for bn in ("Index2", "Index3", "Index4", "Index4_pad", "Thumb3", "Thumb3_pad", "Middle3", "Middle4_pad"):
        r = np.asarray(k.body_pose("LeftHand" + bn).p, float) - bax(p_, R_, 0.0)
        o[bn] = [round(1e3 * float(r @ R_[:, 0])), round(1e3 * float(r @ bdir(R_, 60.0))), round(1e3 * float(r @ bdir(R_, 330.0)))]
    print("PB lkey planned [axial, out, n330]", o, flush=True)
    k.sync(ctx.obs["mj_qpos"])
    return [x[0] for x in ch]


def lkey_pull_knots(ctx, n=8):
    b = lkey_geo(ctx)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    hq = hand_cmd(ctx, "L")
    hm = ctx.hands["L"]
    ch = FH.chain(ctx, "L", [b["pose"](A_END * (i + 1) / n) for i in range(n)], [hq] * n, ko)
    errs = [err_mm(x[1]) for x in ch]
    print("PB lkey pull errs_mm", errs, flush=True)
    print("PB lkey contacts", sorted({(c["a"], c["b"], round(float(c["force"]), 1)) for c in ctx.obs["contacts"]
                                      if "LeftHand" in c["a"] + c["b"] and float(c["force"]) > 0.05}), flush=True)
    ctx.mark(skill="pb", event="lpull_plan", errs=errs)
    return [{k: v for k, v in x[0].items() if k not in hm.lo} for x in ch]


def strip_a_steps(after):
    eR, eL = EFF("R"), EFF("L")
    dig = ("thumb", "index", "middle")
    return [
        Step("R_hold_reach", FH.JointPath("R", lambda c: rhold_plan(c)["knots"], T=2.4, name="R_hold_reach"), lane="R", after=after),
        Step("R_hold_close", FK.LazyHandTo("R", lambda c: (lambda sh: sh.q(sh.w - sh.over_m))(rhold_plan(c)["shape"]), T=0.8, efforts=eR,
                                           until=rhold_touch, name="R_hold_close"), lane="R", after="R_hold_reach"),
        Step("R_hold_sq", SQ.Squeeze("R", HOLD_ENTS, dig, target_N=HOLD_N, on_done=rhold_done, hold_s=0.1, drift_mm=25.0, drift_deg=25.0,
                                    name="R_hold_sq"),
             lane="R", after="R_hold_close"),
        Step("R_keep", FH.JointPath("R", lambda c: [commanded(c, FH.arm_names(c.info, "R") + FH.hand_names(c.info, "R"))], T=0.1,
                                    efforts=eR, hold_s=float(E("PB_KEEP", "50")), name="R_keep", timeout_s=70.0,
                                    until=(lambda c: bool(c.blackboard.get("a_open"))) if TAB else None), lane="R", after="R_hold_sq"),
        Step("L_open", FK.LazyHandTo("L", lambda c: (bb_dump(c, "stem"), (lambda sh: sh.q(sh.w + sh.open_m))(c.blackboard["pick"]["shape"]))[1], T=0.4,
                                     name="L_open"), lane="L", after="L_keep"),
        *(KEY_STEPS if E("PB_KEY", "0") == "1" else []),
        *([] if E("PB_KEY", "0") == "1" else TIP_STEPS + (tab_steps() + (shift_steps() if E("PB_BC", "1") == "1" else []) if TAB else []))]


def _tip_steps():
    eR, eL = EFF("R"), EFF("L")
    dig = ("thumb", "index", "middle")
    if PUSH:
        return [
            Step("L_stem_reach", FH.JointPath("L", lpush_reach, T=2.0, name="L_stem_reach"), lane="L", after="L_open"),
            Step("L_pull", FH.JointPath("L", lpush_knots, T=PULL_T, efforts=eL, hold_s=0.2, name="L_pull",
                                        until=lambda c: a_angle(c) > 0.4), lane="L", after="L_stem_reach"),
        ]
    return [
        Step("L_stem_reach", FH.JointPath("L", lstem_reach, T=2.0, name="L_stem_reach"), lane="L", after="L_open"),
        Step("L_stem_close", FK.LazyHandTo("L", lambda c: (lambda sh: sh.q(max(sh.w - sh.over_m, 0.001)))(lstem_geo(c)["shape"]), T=0.6,
                                           efforts=eL, until=lstem_touch, name="L_stem_close"), lane="L", after="L_stem_reach"),
        Step("L_stem_sq", SQ.Squeeze("L", STEM_ENT, dig, target_N=STEM_N, hold_s=0.05, on_done=lstem_done, drift_mm=25.0, drift_deg=25.0,
                                    name="L_stem_sq"), lane="L", after="L_stem_close"),
        Step("L_pull", FH.JointPath("L", lpull_knots, T=PULL_T, efforts=eL, hold_s=0.2 if TAB else 1.0, name="L_pull",
                                    until=(lambda c: a_angle(c) > 0.4) if TAB else None), lane="L", after="L_stem_sq"),
    ]


class _LazyShape:
    """KeyHold wants the shape at build time; the KeyShape needs the held banana's pose (solved at the reach)."""
    fingers = 1
    W_SQUEEZE = KP.KeyShape.W_SQUEEZE
    ctx = None

    def q(self, w):
        return _LazyShape.ctx.blackboard["lkey"]["ks"].q(w)


TIP_STEPS = _tip_steps()
KEY_STEPS = [
    Step("L_key_reach", FH.JointPath("L", lkey_reach, T=2.2, name="L_key_reach"), lane="L", after="L_open"),
    Step("L_key", KP.KeyHold("L", _LazyShape(), STEM_ENT, "lk", t=K_T, w_open=K_OPEN, F_goal=K_N, timeout_s=60.0), lane="LH", after="L_key_reach"),
    Step("L_pull", FH.JointPath("L", lkey_pull_knots, T=PULL_T, claims=("L_arm",), hold_s=1.0, name="L_pull"), lane="L",
         after="L_key_reach", when=lambda c: bool(c.blackboard.get("lk_held"))),
]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        _LazyShape.ctx = ctx
        # the banana's box in its own frame (a10_banana.py BANANA: x_b -95 mm .. stem end +99 mm, across flats 39 mm,
        # bottom face on z = 0): the builder publishes no aabb, flatpick needs one
        info["constants"]["objects"][BAN].setdefault("aabb", [[-0.095, -0.0225, 0.0], [0.099, 0.0225, 0.039]])
        ctx.info["constants"]["objects"][BAN].setdefault("aabb", [[-0.095, -0.0225, 0.0], [0.099, 0.0225, 0.039]])
        if E("PB_RESUME", "") and info.get("start"):
            import pickle
            if E("PB_BB", ""):
                with open(E("PB_BB", ""), "rb") as f:
                    ctx.blackboard.update(pickle.load(f))
            if E("PB_RESUME", "") in ("stem", "at"):   # DEV: the unpicklable shapes, rebuilt (TipShape.of is deterministic)
                ctx.blackboard.setdefault("rhold", {"shape": FK.TipShape.of(ctx, "R", 0.039, 20.0)})
                ctx.blackboard.setdefault("pick", {"shape": FK.TipShape.of(ctx, "L", 0.045, 20.0)})
            if E("PB_RESUME", "") == "c2":
                ctx.blackboard["hookoff_c"] = True
            print("PB resume", E("PB_RESUME", ""), "t", info["start"]["t"], flush=True)
            if E("PB_RESUME", "") != "at":
                return Plan(*resume_steps(E("PB_RESUME", "")))
        print("PB choose", FK.choose(ctx, BAN), flush=True)
        steps, key = FK.side_pinch_steps("L", BAN, along=ALONG, target_N=PICK_N, lift=0.10, hold_s=0.1, carry=(0.0, 0.0, 0.02),
                                         end_hold_s=0.05, key="pick")
        # the opening reach pressed the back of the L upper arm into the chest (0.6-1.0 s, shoulder flexion lagging
        # the elbow; a static scan: +8 deg shoulder flexion clears it at every frame, abduction does not): a knot early
        # in the path leads with shoulder flexion (PB_ELF deg at PB_ELA of the way to the via); PB_ELB adds abduction at the via
        ELB, ELF, ELA, ELE = float(E("PB_ELB", "0")), float(E("PB_ELF", "0")), float(E("PB_ELA", "0.4")), float(E("PB_ELE", "0"))
        ELC = E("PB_ELC", "")   # deg: the via keeps the clavicle at least this far protracted vs the start (the IK retracts it -15 deg)
        if ELB or ELF or ELC:
            kf0 = steps[0].skill.knots_fn

            def kf(c, kf0=kf0):
                ks = [dict(k) for k in kf0(c)]
                a, f = "L_shoulder_abd", "L_shoulder_flex"
                q0 = commanded(c, list(ks[0]))
                v = ks[0][a]
                ks[0][a] = max(v, q0[a]) + math.radians(ELB)
                if ELC:
                    cp = "L_clav_prot"
                    for k_ in ks[:int(E("PB_ELCN", "1"))]:
                        k_[cp] = max(k_[cp], q0[cp] + math.radians(float(ELC)))
                    print("PB clav via", [round(math.degrees(k_[cp]), 1) for k_ in ks], "start", round(math.degrees(q0[cp]), 1), flush=True)
                if ELF:
                    mid = {n: q0[n] + ELA * (ks[0][n] - q0[n]) for n in ks[0]}
                    mid[f] += math.radians(ELF)
                    mid["L_elbow_flex"] += math.radians(ELE)        # ... with the elbow bent more: the hand rises, not forward into the table edge
                    ks.insert(0, mid)
                print("PB elbow-out via abd_deg", round(math.degrees(v), 1), "->", round(math.degrees(ks[-3][a]), 1),
                      "start", round(math.degrees(q0[a]), 1), "flex lead", ELF, "at", ELA, flush=True)
                return ks
            steps[0].skill.knots_fn = kf
        steps.append(Step("L_upright", FH.JointPath("L", upright_knots("L"), T=UP_T, efforts=EFF("L"), hold_s=0.3,
                                                    name="L_upright"), lane="L", after=steps[-1].name))
        def keep(ctx):
            return [commanded(ctx, FH.arm_names(ctx.info, "L") + FH.hand_names(ctx.info, "L"))]
        # the holding hand keeps its posture and full grip effort (an idle hand is relaxed to 0.1 by the executor)
        if STAGE in ("wrap", "snap", "a", "a2"):
            import s11gf_wrap as SW
            wst, wrapped = SW.steps("L_upright")
        steps.append(Step("L_keep", FH.JointPath("L", keep, T=0.1, efforts=EFF("L"), hold_s=float(E("PB_KEEP", "50")),
                                                 until=(wrapped if STAGE in ("wrap", "snap", "a", "a2") else lambda c: bool(c.blackboard.get("r_held")) and STAGE != "pick"),
                                                 name="L_keep", timeout_s=70.0), lane="L", after="L_upright"))
        if STAGE in ("wrap", "snap", "a", "a2"):
            steps += wst + (TIP_STEPS if STAGE in ("snap", "a", "a2") else []) + (tab_steps() if STAGE == "a" else [])
            if STAGE == "a2":
                import s11gj_strip as SS
                if E("PT_BI", "0") == "1":   # bimanual counter-rotation swing
                    import s11pt_strip as PT
                    steps += tab_steps()[:4] + PT.steps("a", "L_stem_off", EFF("R"), spin=float(E("PB_ASPIN", "45")), T_swing=float(E("PB_TSW", "3.0")))
                else:
                    steps += tab_steps()[:4] + SS.steps("a", "L_stem_off", spin=float(E("PB_ASPIN", "45")), T_swing=float(E("PB_TSW", "3.0")))
        elif STAGE != "pick":
            steps += strip_a_steps("L_upright")
        allst = [Step("mon", FK.Monitor("L", BAN, key, T=float(E("PB_MON", "12"))), lane="mon")] + steps
        if E("PB_RESUME", "") == "at" and info.get("start"):
            # DEV: resume at any snapshot of an official-path run: the steps that run finished by then are dropped
            # (its plan_log.json, PB_STEPLOG); a step running at the snapshot restarts
            lg = json.load(open(E("PB_STEPLOG", "")))["steps"]
            t0 = float(info["start"]["t"])
            done = {n for n, v in lg.items() if v.get("t_end") is not None and v["t_end"] <= t0 + 1e-6}
            allst = [s_ for s_ in allst if s_.name not in done]
            nm = {s_.name for s_ in allst}
            for s_ in allst:
                if s_.after is not None and s_.after not in nm:
                    s_.after = None
            print("PB resume at", t0, "first steps", [s_.name for s_ in allst][:6], flush=True)
        return Plan(*allst)
