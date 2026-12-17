"""fold_towel v3 (2026-12-10): E1-E5 (thirds attempted, E6 not reached); base: a half-fold plan
(49.83) + a thirds chain + fixes. Half fold: seated lean 25, far-corner pinches, peel, lay, half fold. Then
thirds (end-middle pinch, arc about the 1/3 line, FK-corrected pinch knots): the L end first, the R end over it (pinned
defaults c3 0.06, first3 L, dz3 0: both flaps let go 3 cm up). The thirds homes no longer jam the elbow into the belly
(337 N, trunk twisted 7 deg): up, back, then IK knots for the upright home wrist 14 cm above and on it with the trunk leaned
(elbow out), the plain home after the sit-back. This config scored 50.61 on an exact resume (dev).
Knobs: env FT_KV (json), dev only."""
import json, os, sys
from pathlib import Path
import numpy as np
for _p in (Path(__file__).resolve().parents[1],):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from _lib import clothpinch as CP  # noqa: E402
from _lib import clothfold as CF  # noqa: E402
from _lib import clothpick as CK  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import seatlean as SL  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.reach import commanded  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402

KV = json.loads(os.environ.get("FT_KV", "{}"))
CLOTH, Z = "towel", np.array([0.0, 0.0, 1.0])


def g(k, d):
    return type(d)(KV[k]) if k in KV else d


def edges(G, V):
    """Live towel edges: unit axes ex (to the subject's right) and ey (away), corners nl nr fl fr."""
    fr = G.frame(V)
    ex, ey = fr["ex"], fr["ey"]
    c = {k: fr[k] for k in ("c00", "c10", "c01", "c11")}
    if ex[0] < 0:
        ex = -ex; c = {"c00": c["c10"], "c10": c["c00"], "c01": c["c11"], "c11": c["c01"]}
    if ey[1] < 0:
        ey = -ey; c = {"c00": c["c01"], "c01": c["c00"], "c10": c["c11"], "c11": c["c10"]}
    return {"ex": ex, "ey": ey, "nl": c["c00"], "nr": c["c10"], "fl": c["c01"], "fr": c["c11"], "V": V}


class Reset(Skill):
    """Clear a hand's clothpick blackboard flags before it picks again."""
    name = "ft_reset"
    claims = ()

    def __init__(self, side):
        self.side = side

    def start(self, ctx):
        for k_ in ("_held", "_failed", "_released", "_open", "_try"):
            ctx.blackboard.pop(CF.KEY[self.side] + k_, None)

    def step(self, ctx):
        return Status.DONE


def corner_pinch(ctx, side, E, base, via=True, iny=None):
    sg = 1.0 if side == "R" else -1.0
    ex, ey = E["ex"], E["ey"]
    p = E["f" + side.lower()] - sg * ex * g("inx", 0.03) - ey * (g("iny", 0.035) if iny is None else iny)
    near = np.linalg.norm(E["V"][:, :2] - p[:2], axis=1) < 0.04
    p[2] = float(E["V"][near, 2].max())
    u = CP.unit(ey + sg * g("ux", 0.4) * ex)
    a = CP.unit(ey * g("ay", 0.6) - Z * 0.8)
    return CF.plan_pinch(ctx, side, p, Z, u, base=base, w0=g("w0", 0.05), a=a, h=g("h", 0.012), pre=g("pre", 0.10),
                         **(dict(via_abs=(g("vy", -0.17), g("vz", 0.95))) if via else dict(via=None)))


def home_knots(ctx, side, pl, end, w1=0.3, hz1=None):
    """d3: the hands went from above the folded towel straight to the lap and swept it off the table edge (all fingertips on
    it at 19-20 s): go straight up, then back behind the table edge (hand orientation loose), then down."""
    e = np.asarray(end, float)
    k1, e1 = CF.wrist_knots(ctx, side, pl, [tuple(e + np.array([0.0, 0.0, g("hz", 0.12) if hz1 is None else hz1]))], w_rot=w1)
    k2, e2 = CF.wrist_knots(ctx, side, pl, [tuple(e + np.array([0.0, g("hb", -0.13), g("hz2", 0.10)]))], w_rot=0.03)
    if g("h3", 1) == 0:
        return [k1[0], k2[0]], e1 + e2
    # from the back knot the joint-space move to the lap swung the fingers forward and down onto the folded towel
    # at the near table edge (20.5 s, both hands): first drop the wrist behind the edge, near table height, then the lap
    zT = float(ctx.constants["table"]["z_top"]) if hasattr(ctx, "constants") else 0.74
    P = np.asarray(pl["P_grasp"].p, float)
    w3 = np.array([P[0] * g("hx3", 0.9), g("hy3", -0.20), zT + g("hz3", 0.04)])
    k3, e3 = CF.wrist_knots(ctx, side, pl, [tuple(w3 - P)], w_rot=0.03)
    return [k1[0], k2[0], k3[0]], e1 + e2 + e3


class Policy(PlanPolicy):
    def build(self, info, ctx):
        V = CP.cloth_verts(ctx, CLOTH)
        G = CF.ClothGeom(info["constants"]["objects"][CLOTH], V)
        E = edges(G, V)
        lean = g("lean", 25.0)
        base = SL.lean_targets(ctx, lean)
        sides = ["L", "R"]
        pk = dict(F_hold=g("Fh", 4.0), F_max=g("Fmax", 10.0), effort=g("eff", 0.7))
        steps, last, plans, home = [], {}, {}, {}
        steps.append(Step("lean", SL.SeatedLean(lean, T=g("Tlean", 1.6), until=lambda c: bool(c.blackboard.get("ft_all_done")),
                                                back=True), lane="trunk"))
        for s in sides:
            pl = plans[s] = corner_pinch(ctx, s, E, base)
            print("PINCH", s, "err mm", np.round(pl["err_mm"], 1).tolist(), flush=True)
            home[s] = commanded(ctx, list(pl["knots"][-1]))
            st, _, last[s] = CF.pick_steps(s, CLOTH, pl, T_reach=g("Tr", 2.2), depth=g("depth", 0.03), pinch_kw=pk)
            steps += st
        W = float(np.linalg.norm((E["fl"] - E["nl"])[:2]))
        ey = E["ey"]
        # pick-up (E3): the far edge up and towards the body; lay-back (E4): down onto its old place, drawn slightly away
        # a 45 deg peel (a2: lifting 22 cm while pulling in 12 cm left 10 cm of slack that folded under on the way down):
        # the edge rises as far as it comes in, so the lifted part hangs and the rest stays flat; the lay-back reverses it
        lz = g("lz", 0.16)
        ly = g("ly", lz)
        up = [tuple(-ey * ly * 0.5 + Z * lz * 0.5), tuple(-ey * ly + Z * lz)]
        down = [tuple(-ey * ly * 0.5 + Z * lz * 0.5), tuple(ey * 0.0 + Z * g("lz2", 0.02)), tuple(ey * g("dy", 0.01) + Z * g("dz", -0.008))]     # dz < 0: press the gathers flat (E4 while held)
        travel = -ey * (W - g("c", 0.025))
        offs = [tuple(np.asarray(o) + ey * g("dy", 0.01)) for o in CF.arc_offsets(travel[:2], k=g("k", 0.9), z_end=g("ze", 0.03))]
        offs_off = [tuple(np.asarray(offs[-1]) + np.array([0.0, g("oy", -0.02), g("oz", 0.06)]))]
        npo = len(offs)
        pitch = [g("cpitch", 0.0) * max(0.0, (i - 1) / (npo - 2)) for i in range(npo)]
        ku, kd, kn, ko, kh0 = {}, {}, {}, {}, {}
        for s in sides:
            sg = 1.0 if s == "R" else -1.0
            ku[s], e1 = CF.wrist_knots(ctx, s, plans[s], up)
            # at the end of the lay-back each hand draws 'sx' outward along the far edge so the held hem is taut (without it the
            # hands 30 cm apart vs 32 cm of cloth between the pinch sites -> the hem buckled into a 2.0-2.7 cm ridge, no E4)
            sp = np.asarray(E["ex"]) * sg * g("sx", 0.006)
            dn = [tuple(np.asarray(o) + sp * (i / (len(down) - 1))) for i, o in enumerate(down)]
            of_s = [tuple(np.asarray(o) + sp * g("sxc", 1.0)) for o in offs]
            kd[s], e2 = CF.wrist_knots(ctx, s, plans[s], dn)
            kn[s], e3 = CF.wrist_knots(ctx, s, plans[s], of_s, pitch=[sg * p for p in pitch] if any(pitch) else None)
            ko[s], e4 = CF.wrist_knots(ctx, s, plans[s], [tuple(np.asarray(offs_off[0]) + sp * g("sxc", 1.0))])
            kh0[s], eh = home_knots(ctx, s, plans[s], of_s[-1])
            print("HOME", s, eh, flush=True)
            print("KNOTS", s, "up", e1, "down", e2, "fold", e3, "off", e4, flush=True)
        both = lambda c: CF.both_held(c, sides)
        for s in sides:
            steps.append(Step(f"up{s}", FH.JointPath(s, ku[s], g("Tu", 1.6), name=f"up{s}", hold_s=0.05, claims=(f"{s}_arm",)),
                              lane=s, after=last[s], when=both))
            steps.append(Step(f"down{s}", FH.JointPath(s, kd[s], g("Td", 2.0), name=f"down{s}", hold_s=0.05, claims=(f"{s}_arm",)),
                              lane=s, after=f"up{s}"))
        st2_ref = []
        if g("repick", 0) == 0:          # b runs: fold straight from the lay-back hold (the gathers stand 3.6 cm: no E4)
            steps.append(Step("laid", CF.Wait(g("Tlaid", 1.5), flag="ft_laid"), lane="cf", after="downR"))
            st, lastc = CF.carry_steps("half", sides, kn, after={s: f"down{s}" for s in sides}, T=g("Tc", 3.5), settle=g("settle", 1.5),
                                       off_knots=ko, T_off=g("Toff", 1.0), when=lambda c: both(c) and bool(c.blackboard.get("ft_laid")))
        else:                            # let go, the towel settles flat (E4), pick the far corners again, fold from there
            koff = {}
            for s in sides:
                koff[s], e5 = CF.wrist_knots(ctx, s, plans[s], [(0.0, -0.02, g("oz1", 0.06))])
                steps.append(Step(f"rel1{s}", CK.Release(CF.KEY[s]), lane=f"cf{s}", after=f"down{s}"))
                steps.append(Step(f"off1{s}", FH.JointPath(s, koff[s], g("Toff1", 0.8), name=f"off1{s}", hold_s=0.05, claims=(f"{s}_arm",)),
                                  lane=s, after=f"down{s}", when=lambda c, s=s: bool(c.blackboard.get(CF.KEY[s] + "_released"))))
                steps.append(Step(f"reset{s}", Reset(s), lane=f"cf{s}", after=f"off1{s}"))
            steps.append(Step("laid", CF.Wait(g("Tlaid", 0.7), flag="ft_laid"), lane="cf", after="off1R",
                              when=lambda c: all(not c.blackboard.get(CF.KEY[s] + "_held") for s in sides)))
            st2, last2, kn2, ko2 = {}, {}, {}, {}
            st2_ref.append(st2)

            def plan2(c, s):
                if s not in st2 and g("inplace", 0) == 1:      # re-grip in place: the first plan, reach = the grasp knot only
                    st2[s] = dict(pl=dict(plans[s], knots=[plans[s]["knots"][-1]]), kn=kn[s], ko=ko[s], kh=kh0[s])
                if s not in st2:
                    V2 = CP.cloth_verts(c, CLOTH)
                    E2 = edges(G, V2)
                    # c1: planned without the via the R IK fell 22 mm short (fold knots 24-40 mm): plan with the via (good seed),
                    # then reach straight to the pre-grasp (the hand is already up over the towel)
                    pl = corner_pinch(c, s, E2, base, via=g("via2", 1) == 1, iny=g("iny2", 0.035))
                    if g("via2", 1) == 1:
                        pl = dict(pl, knots=list(pl["knots"])[1:])
                    W2 = float(np.linalg.norm((E2["fl"] - E2["nl"])[:2]))
                    tr = -E2["ey"] * (W2 - g("c", 0.025))
                    of = CF.arc_offsets(tr[:2], k=g("k", 0.9), z_end=g("ze", 0.03))
                    oo = [tuple(np.asarray(of[-1]) + np.array([0.0, g("oy", -0.02), g("oz", 0.06)]))]
                    k1, e1 = CF.wrist_knots(c, s, pl, of)
                    k2, e2 = CF.wrist_knots(c, s, pl, oo)
                    # c2: the home path from the off pose through the first plan's via clipped the table edge with the index tip
                    # (75 N at 25.9 s): go up and back first
                    kh, e3 = home_knots(c, s, pl, of[-1])
                    print("PICK2", s, "t", round(c.t, 2), "err", np.round(pl["err_mm"], 1).tolist(), "fold", e1, "off", e2, "homeup", e3, flush=True)
                    st2[s] = dict(pl=pl, kn=k1, ko=k2, kh=kh)
                return st2[s]
            for s in sides:
                stp, _, last2[s] = CF.pick_steps(s, CLOTH, lambda c, s=s: plan2(c, s)["pl"], T_reach=g("Tr2", 1.2), depth=g("depth", 0.03),
                                                 pinch_kw=pk, tag="2", after=f"reset{s}", when=lambda c: bool(c.blackboard.get("ft_laid")))
                steps += stp
                kn2[s] = lambda c, s=s: plan2(c, s)["kn"]
                ko2[s] = lambda c, s=s: plan2(c, s)["ko"]
            st, lastc = CF.carry_steps("half", sides, kn2, after=last2, T=g("Tc", 3.5), settle=g("settle", 1.5), off_knots=ko2, T_off=g("Toff", 1.0))
        steps += st
        if g("thirds", 1) == 1:
            steps += thirds_steps(ctx, G, base, pk, lastc, home)
            return Plan(*steps)
        for s in sides:
            hk = ((lambda c, s=s: list(st2_ref[0][s]["kh"]) + [dict(home[s])]) if st2_ref else list(kh0[s]) + [dict(home[s])])
            steps.append(Step(f"home{s}", FH.JointPath(s, hk, g("Th", 3.5), name=f"home{s}"),
                              lane=s, after=lastc[s], when=lambda c: bool(c.blackboard.get("cf_half_done"))))
        steps.append(Step("alldone", CF.Wait(0.3, flag="ft_all_done"), lane="cf", after="half_done",
                          when=lambda c: bool(c.blackboard.get("cf_half_done"))))
        return Plan(*steps)


def end_pinch(ctx, side, V, base):
    """Thirds: pinch at the strip's END, mid-width (+ py), axis 'ang' deg from ey toward the end, so the index lands at the
    end edge (inx = pinch centre from the end edge) and draws the end hem to the planted thumb. Returns (plan, fold line x)."""
    sg = 1.0 if side == "R" else -1.0
    x0, x1 = float(V[:, 0].min()), float(V[:, 0].max())
    y0, y1 = float(np.percentile(V[:, 1], 1)), float(np.percentile(V[:, 1], 99))
    L = x1 - x0
    xe = x1 if side == "R" else x0
    p = np.array([xe - sg * g("inx3", 0.02), 0.5 * (y0 + y1) + g("py3", 0.01), 0.0])
    near = np.linalg.norm(V[:, :2] - p[:2], axis=1) < 0.03
    p[2] = float(V[near, 2].max())
    th = np.radians(g("ang3", 45.0))
    ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    u = CP.unit(ey * np.cos(th) + sg * ex * np.sin(th))
    a = CP.unit(ey * g("ay", 0.6) - Z * 0.8)
    pl = CF.plan_pinch(ctx, side, p, Z, u, base=base, w0=g("w03", 0.05), a=a, h=g("h", 0.012), pre=g("pre3", 0.08), via=None)
    xf = xe - sg * L / 3.0
    return pl, xf, L


def _pinch_pt(ctx, side, sol):
    """FK of the pinch point (mid thumb tip - index tip) at an IK solution's posture (private kin model)."""
    import mujoco
    k = ctx.kin
    k.d.qpos[:] = sol.qpos
    mujoco.mj_kinematics(k.m, k.d)
    pre = "Right" if side == "R" else "Left"
    return 0.5 * (k.d.xpos[k.m.body(pre + "HandIndex4").id] + k.d.xpos[k.m.body(pre + "HandThumb3").id])


def pinch_knots(ctx, side, pl, offsets, w_rot=0.03, iters=2):
    """Like CF.wrist_knots, but the offsets are for the PINCH point: with a loose hand orientation (w_rot 0.03, needed for
    reach) the hand yaws in the carry and a wrist offset moved the fingertips 2-7 cm farther than planned (t5: the L pinch went
    27 cm for a 20 cm plan and dragged the pile). Corrects each wrist target by the FK pinch error, `iters` times."""
    from hoigenbench.skills.kin import Pose
    base = pl.get("base")
    ko = FH.keep_outs(ctx, side, table=False)
    P_g = pl["P_grasp"]
    c0 = _pinch_pt(ctx, side, pl["sols"][-1][1])
    offs = [np.asarray(o, float) for o in offsets]
    corr = [np.zeros(3) for _ in offs]
    for it in range(iters + 1):
        poses = [Pose(P_g.p + o + cr, P_g.R) for o, cr in zip(offs, corr)]
        sols = CF._chain(ctx, side, poses, pl["q_open"], ko, pl["seed"], base, w_rot=w_rot)
        errs = [(c0 + o) - _pinch_pt(ctx, side, so) for o, (_, so) in zip(offs, sols)]
        if it < iters:
            corr = [cr + e for cr, e in zip(corr, errs)]
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return ([CF._own(ctx, side, q, hand=False) for q, _ in sols],
            [round(float(np.linalg.norm(e)) * 1e3, 1) for e in errs])


def _home_path(c, s, kh, home, lean_deg, leaned, pl=None, base=None):
    """The thirds home path. In a dev run the R hand homed while the trunk was still leaned; the knot behind the table edge
    (k3, loose orientation) and the joint-space move from it put the R elbow into the belly (RightForeArm-Spine1 up to 337 N,
    Chest-RightArm 258 N, 30-40 s; shoulder abd stayed -22 deg vs home +12) and the push TWISTED the trunk 7 deg
    (Spine2_rot + Chest_rot) -> the L carry overshot 8 cm and dragged the stack. a1 (M): a joint knot with shoulder flex + 20
    put the forearm level at the table edge, fingertips under the table, and home + lean put the hand on the towel.
    Now (hp3 2): up, back (k1, k2), then IK knots for the WRIST of the upright home pose, 14 cm above it (A) and on it (H),
    with the trunk leaned (base), seeded from the home posture (elbow out to the side). First hand: ends at H while leaned,
    plain home after the sit-back; second hand: A, then the plain home (it homes during the sit-back)."""
    import math
    from hoigenbench.skills.kin import Pose
    k = c.kin
    up = dict(base)
    for n, f in zip(SL.FLEX, SL.SPLIT):
        if n in up:
            up[n] = up[n] - math.radians(lean_deg) * f
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(up); k.set_commanded(home); k._fk()
    W0 = k.wrist(s)
    k.sync(c.obs["mj_qpos"])
    ko = FH.keep_outs(c, s, table=True)
    hq = pl["q_open"]
    pA = W0.p + np.array([0.0, g("hAy", 0.0), g("hAz", 0.14)])
    pH = W0.p + np.array([0.0, g("hHy", 0.02), g("hHz", 0.01)])
    sols = CF._chain(c, s, [Pose(pA, W0.R), Pose(pH, W0.R)], hq, ko, dict(home), base, w_rot=g("hwr", 0.3))
    A, H = (CF._own(c, s, q, hand=False) for q, _ in sols)
    errs = [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols]
    pre = "Right" if s == "R" else "Left"
    info = {}
    for nm, post in (("A", A), ("H", H)):
        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(base); k.set_commanded(post); k._fk()
        info[nm] = {b: np.round(k.body_pose(pre + b).p, 3).tolist() for b in ("ForeArm", "Hand", "HandMiddle4")}
    k.sync(c.obs["mj_qpos"])
    print("HOMEPATH", s, "W0", np.round(W0.p, 3).tolist(), "err", errs, info, flush=True)
    if g("probe", 0) == 1:
        raise SystemExit("probe done")
    Hf = dict(home); Hf.update(H)
    Af = dict(home); Af.update(A)
    return [kh[0], kh[1], Af, Hf] if leaned else [kh[0], kh[1], Af, dict(home)]


def _thumb_release(st, name, s, pinch):
    """In a dev run the flipped flap slid ~4 cm toward the far side while the pinch opened (34.4-35.0 s, no hand contact after
    35.5 s): opening the index pushes it. Replace carry_steps' Release + lift by clothrelease.release_steps: thumb
    opens first, the index keeps its posture, the hand slides back along the index axis (slowed while the index still feels
    the cloth), then opens and the carry's done flag is set."""
    from _lib import clothrelease as CR
    drop = {f"{name}_rel{s}", f"{name}_off{s}", f"{name}_done"}
    out = [x for x in st if x.name not in drop]
    rs, last = CR.release_steps(s, CLOTH, pinch, after=f"{name}_settle", key=CF.KEY[s], out=g("rlo", 0.07), T_out=g("rlT", 1.6),
                                sink=g("rls", 0.0), tag=f"rl3{s}")
    out += rs
    out.append(Step(f"{name}_done", CF.Wait(0.05, flag=f"cf_{name}_done"), lane="cf", after=last))
    return out, {s: last}


def thirds_steps(ctx, G, base, pk, lastc, home):
    """Thirds (E6 = letter fold): the FIRST hand (knob first3, R default) pinches its end, carries it on an arc
    about its fold line onto the middle, settles, releases, lifts off and goes home (elbow-out path, lean-compensated home);
    meanwhile the other hand picks its end; when the first is off, it folds over the stack the same way. Plans from the live
    strip at each pick. Then the sit-back, both homes, tail."""
    st3, steps = {}, []
    s1 = "L" if g("first3", "L") == "L" else "R"
    s2 = "R" if s1 == "L" else "L"
    lean_deg = g("lean", 25.0)

    def plan3(c, s):
        if s not in st3:
            V = CP.cloth_verts(c, CLOTH)
            pl, xf, L = end_pinch(c, s, V, base)
            sg = 1.0 if s == "R" else -1.0
            xp = float(pl["p"][0])
            tr = np.array([-sg * (2.0 * abs(xp - xf) - g("c3", 0.06) - g("c3" + s, 0.0)), 0.0])
            zend = g("ze3", 0.03) + (g("dz3", 0.0) if s == s2 else 0.0)
            of = CF.arc_offsets(tr, k=g("k3", 0.9), z_end=zend)
            oo = [tuple(np.asarray(of[-1]) + np.array([0.0, 0.0, g("oz3", 0.06)]))]
            os3 = g("os3", 0.0)
            if os3 > 0:
                # after the arc the hand is flipped and the thumb lies UNDER the flap near its end edge; lifting straight
                # up hooked the flap / the towel (b2: R fingertip on the towel 35-37.5 s, towel dragged into the lap). Slide out
                # past the folded end edge (on along the fold direction), low, then up.
                e0 = np.asarray(of[-1], float)
                oo = [tuple(e0 + np.array([-sg * os3, 0.0, g("osz", 0.012)])), tuple(e0 + np.array([-sg * 1.5 * os3, 0.0, g("oz3", 0.06)]))]
            kn, e1 = pinch_knots(c, s, pl, of, w_rot=g("wr3", 0.03))
            ko, e2 = pinch_knots(c, s, pl, oo, w_rot=g("wr3", 0.03))
            kh, e3 = home_knots(c, s, pl, oo[-1], w1=0.03, hz1=g("hz3", 0.05))
            if g("hp3", 1) == 1:
                kh = _home_path(c, s, list(kh), home[s], lean_deg, leaned=(s == s1), pl=pl, base=base)
            print("PICK3", s, "t", round(c.t, 2), "p", np.round(pl["p"], 3).tolist(), "xf", round(xf, 3), "L", round(L, 3), "travel", np.round(tr, 3).tolist(),
                  "err", np.round(pl["err_mm"], 1).tolist(), "carry", e1, "off", e2, "home", e3, flush=True)
            st3[s] = dict(pl=pl, kn=kn, ko=ko, kh=kh)
        return st3[s]

    half = lambda c: bool(c.blackboard.get("cf_half_done"))
    # first end
    steps.append(Step(f"reset3{s1}", Reset(s1), lane=f"cf{s1}3", after=lastc[s1], when=half))
    stp, pin1, l1 = CF.pick_steps(s1, CLOTH, lambda c: plan3(c, s1)["pl"], T_reach=g("Tr3", 1.5), depth=g("depth", 0.03),
                               pinch_kw=pk, tag="3", after=f"reset3{s1}")
    steps += stp
    st, last1 = CF.carry_steps(f"t3{s1}", [s1], {s1: lambda c: plan3(c, s1)["kn"]}, after={s1: l1}, T=g("Tc3", 3.5),
                               settle=g("settle3", 1.0), off_knots={s1: lambda c: plan3(c, s1)["ko"]}, T_off=g("Toff3", 1.0))
    if g("rl3", 0) == 2:
        st, last1 = _thumb_release(st, f"t3{s1}", s1, pin1)
    steps += st
    hpath = (lambda s: (lambda c: list(plan3(c, s)["kh"]))) if g("hp3", 1) == 1 else \
        (lambda s: (lambda c: list(plan3(c, s)["kh"]) + [dict(home[s])]))
    steps.append(Step(f"home{s1}", FH.JointPath(s1, hpath(s1), g("Th", 3.5), name=f"home{s1}"),
                      lane=s1, after=last1[s1], when=lambda c: bool(c.blackboard.get(f"cf_t3{s1}_done"))))
    # second end: picks while the first end is carried, folds when the first hand is off
    steps.append(Step(f"reset3{s2}", Reset(s2), lane=f"cf{s2}3", after=lastc[s2],
                      when=lambda c: half(c) and bool(c.blackboard.get(f"cp{s1}_held"))))
    stp, pin2, l2 = CF.pick_steps(s2, CLOTH, lambda c: plan3(c, s2)["pl"], T_reach=g("Tr3", 1.5), depth=g("depth", 0.03),
                               pinch_kw=pk, tag="3", after=f"reset3{s2}")
    steps += stp
    st, last2 = CF.carry_steps(f"t3{s2}", [s2], {s2: lambda c: plan3(c, s2)["kn"]}, after={s2: l2}, T=g("Tc3", 3.5),
                               settle=g("settle3", 1.0), off_knots={s2: lambda c: plan3(c, s2)["ko"]}, T_off=g("Toff3", 1.0),
                               when=lambda c: CF.both_held(c, [s2]) and bool(c.blackboard.get(f"cf_t3{s1}_done")))
    if g("rl3", 0) >= 1:
        st, last2 = _thumb_release(st, f"t3{s2}", s2, pin2)
    steps += st
    steps.append(Step(f"home{s2}", FH.JointPath(s2, hpath(s2), g("Th", 3.5), name=f"home{s2}"),
                      lane=s2, after=last2[s2], when=lambda c: bool(c.blackboard.get(f"cf_t3{s2}_done"))))
    # the trunk sits back when the last fold is let go (t3: homing leaned swept the towel); the first hand then goes from its
    # lean-compensated home to the plain home together with the sit-back
    steps.append(Step("alldone", CF.Wait(0.3, flag="ft_all_done"), lane="cf2", after=f"t3{s2}_done"))
    if g("hp3", 1) == 1:
        steps.append(Step(f"home{s1}b", FH.JointPath(s1, lambda c: [dict(home[s1])], g("Thb", 1.6), name=f"home{s1}b"),
                          lane=s1, after=f"home{s1}", when=lambda c: bool(c.blackboard.get("ft_all_done"))))
    steps.append(Step("tail", CF.Wait(g("Ttail", 2.0)), lane="cf", after=f"home{s2}"))
    return steps


def make_policy(info=None):
    return Policy()
