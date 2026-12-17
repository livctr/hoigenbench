"""One strip pull for the R-wrap hold (earlier gate recipe): the L wrist = strip k's upper TIP frame x the
validated strip-b pinch (official run at 50 s), spun by SPIN about the strip normal; pre -> pinch -> swing about the lower
hinge (lower angle -> TH_END) with the upper hinge as measured. Banana pose / hinge angles from obs."""
import math, os, sys
import numpy as np
import geo
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose
from hoigenbench.sim.objects import a10_banana as AB
from _lib import finehand as FH, posture as PO

CUP = float(os.environ.get("PB_CUP", "0.065"))
_P, G = geo.params(CUP)
_C = {}


def _tpl():
    if "rel" not in _C:   # the template (v3 official run, strip-b pinch at 50 s) frozen in pb_tpl.json
        import json
        d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pb_tpl.json")))
        _C["rel"] = (np.array(d["rel_p"]), np.array(d["rel_R"]))
        _C["hq"] = dict(d["hq"])
    return _C["rel"], _C["hq"]


def goal(ctx, k, thL, thU, spin, back=0.0, tipx=0.0, roll=None, phi=None):
    (rel_p, rel_R), _ = _tpl()
    o = ctx.scene.obj("banana"); PB, Rb = np.asarray(o.pos, float), np.asarray(o.R, float)
    al = AB.FLAPS[k]
    pt, Rt = geo.upper_frame(G, al, thL, thU)
    Rk = Rb @ Rt @ geo.rot([1, 0, 0], math.radians(al - 180))
    n_w = Rk @ np.array([0, -1.0, 0])
    Rs = geo.rot(n_w, math.radians(spin))
    sh = np.array(eval(os.environ.get('PB_SOFF', '(0.0, 0.0, 0.0)')))   # template shift in the tip frame (m): +x toward the tip
    pw = PB + Rb @ pt
    piv = pw + Rk @ np.array([float(os.environ.get("PB_SPIV", "-0.026")), 0.0, 0.0])   # spin about the normal through the PINCH point
    sv = np.array(eval(os.environ.get('PB_SOFFS', '(0.0, 0.0, 0.0)')))  # shift AFTER the spin, strip frame (x to the tip, y = -outward, z = -hinge axis)
    P = piv + Rs @ (pw + Rk @ (rel_p + sh) - piv) + Rk @ (sv + np.array([tipx, 0.0, 0.0])) + back * n_w
    R_ = Rs @ Rk @ rel_R
    phi = float(os.environ.get("PB_PHI", "0")) if phi is None else phi
    if phi:    # turn the hand about the pinch line (thumb -> index, measured in a dev run) through the pinch midpoint
        u = Rk @ (np.array([16.0, 28.0, 5.0]) / 32.6); c = pw + Rk @ np.array([0.020, 0.011, -0.012]); Rp = geo.rot(u, math.radians(phi))
        P, R_ = c + Rp @ (P - c), Rp @ R_
    roll = float(os.environ.get("PB_ROLL", "0")) if roll is None else roll
    if roll:   # roll the stem pinch about the stem's axis (through its centre)
        c = pw + Rk @ np.array([0.010, G["a_mid"], 0.0]); Rr = geo.rot(Rk[:, 0], math.radians(roll))
        P, R_ = c + Rr @ (P - c), Rr @ R_
    return Pose(P, R_)   # (the earlier gate spun about the tip: spin 180 = hand past the tip)


def ang(ctx, k, h):
    if h == "U" and os.environ.get("PB_THUF", "") != "":      # the snapped upper hinge falls shut again ~2 s later
        return math.radians(float(os.environ["PB_THUF"]))
    return float(ctx.obs["extra"].get(f"banana_{k}{h}_x", 0.0))


def _solve(ctx, goals, hq):
    Q, E = [], []
    for g in goals:
        r = PO.natural_solve(ctx, "L", {0: g}, hand_q=hq, backend="kin", modes=("adl",))
        arm = {n: v for n, v in r.q.items() if n.startswith("L_") and n.split("_")[1] not in ("thumb", "index", "middle", "ring", "little")}
        Q.append({**arm, **hq}); E.append(round(float(r.err_mm), 1))
    return Q, E


def steps(k, after, spin=45.0, th_end=105.0, n=6, T_swing=3.0):
    def hq_open():
        _, hq = _tpl(); return {n_: 0.45 * v for n_, v in hq.items()}

    def pre_knots(ctx):
        thL, thU = ang(ctx, k, "L"), ang(ctx, k, "U")
        _C[k] = (thL, thU)
        apx = float(os.environ.get("PB_APX", "0"))
        if apx > 0:   # straddle the strip beyond its tip, then slide down it (an approach from outside pushes the free link shut)
            gs = [goal(ctx, k, thL, thU, spin, back=0.03, tipx=apx), goal(ctx, k, thL, thU, spin, tipx=apx), goal(ctx, k, thL, thU, spin)]
        else:
            gs = [goal(ctx, k, thL, thU, spin, back=0.05), goal(ctx, k, thL, thU, spin, back=0.0)]
        Q, E = _solve(ctx, gs, hq_open())
        print(f"S11GF strip {k} pre thL {math.degrees(thL):.1f} thU {math.degrees(thU):.1f} errs {E}", flush=True)
        ctx.mark(skill="s11gf", event=f"strip_{k}_pre", errs=E)
        return Q

    def close_knots(ctx):
        _, hq = _tpl()
        thL, thU = _C[k]
        Q, E = _solve(ctx, [goal(ctx, k, thL, thU, spin)], hq)
        return Q

    def swing_knots(ctx):
        _, hq = _tpl()
        thL0, thU = ang(ctx, k, "L"), ang(ctx, k, "U")
        ue = os.environ.get("PB_UEND", "")
        if ue != "":   # phase 1 the upper link out to its stop (range_U), phase 2 the band about the lower hinge
            thU1 = math.radians(float(ue)); n1 = int(os.environ.get("PB_N1", "3"))
            gs = [goal(ctx, k, thL0, thU + (thU1 - thU) * (i + 1) / n1, spin) for i in range(n1)]
            gs += [goal(ctx, k, thL0 + (math.radians(th_end) - thL0) * (i + 1) / n, thU1, spin) for i in range(n)]
        else:
            gs = [goal(ctx, k, thL0 + (math.radians(th_end) - thL0) * (i + 1) / n, thU, spin) for i in range(n)]
        Q, E = _solve(ctx, gs, hq)
        print(f"S11GF strip {k} swing errs {E}", flush=True)
        ctx.mark(skill="s11gf", event=f"strip_{k}_swing", errs=E)
        return Q

    def open_knots(ctx):
        from hoigenbench.skills.reach import commanded
        return [{**commanded(ctx, FH.arm_names(ctx.info, "L")), **hq_open()}]

    eff = {f"L_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
    return [Step(f"L_{k}pre", FH.JointPath("L", pre_knots, 1.6, name=f"L_{k}pre"), lane="L", after=after),
            Step(f"L_{k}close", FH.JointPath("L", close_knots, 0.6, efforts=eff, hold_s=0.2, name=f"L_{k}close"), lane="L", after=f"L_{k}pre"),
            Step(f"L_{k}swing", FH.JointPath("L", swing_knots, T_swing, efforts=eff, hold_s=0.3, name=f"L_{k}swing"), lane="L", after=f"L_{k}close"),
            Step(f"L_{k}open", FH.JointPath("L", open_knots, 0.4, name=f"L_{k}open"), lane="L", after=f"L_{k}swing")]
