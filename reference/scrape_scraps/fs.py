"""Fork pick for scrape_scraps v3: flatpick side TIP pinch (thumb vs index + middle tips) across
the fork's 13 mm handle at fork-x FK_X (handle raised 3.5-8 mm off the table), under the held plate; lift; then scrape."""
import os, math, json, numpy as np
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose
from _lib import finehand as FH, flatpick as FK, squeeze as SQ, inhand as IH
E = os.environ.get
g = lambda n, d: float(E(n, str(d)))
J = lambda n, d: json.loads(E(n, d))
UP = np.array([0.0, 0.0, 1.0])
S, OBJ, KEY = "R", "fork", "fk"
DIG = ("thumb", "index", "middle")


def st(ctx):
    bb = ctx.blackboard
    if KEY not in bb:
        b = FK.plan_side(ctx, S, OBJ, along=g("FK_X", -0.045), w=g("FK_W", 0.013), lean_deg=g("FK_LEAN", 20.0),
                         clear=g("FK_CLR", 0.0015), pitches=tuple(J("FK_PITCHES", "[0, 12, -12, 24]")))
        sh, P = b["shape"], b["pose"]
        ko = FH.keep_outs(ctx, S, finger_table_m=0.0)
        q_open = sh.q(sh.w + sh.open_m)
        vb = J("FK_VIA", "[0.0, -0.12, 0.05]"); pr = J("FK_PRE", "[0.0, -0.02, 0.04]")
        via = Pose(P.p + np.array(vb), P.R)
        pre = Pose(P.p + np.array(pr), P.R)
        ch = FH.chain(ctx, S, [via, pre, P], [q_open] * 3, ko)
        b["knots"] = [c[0] for c in ch]
        print("FK reach errs_mm", [round(1e3 * float(c[1].pos_err_m), 1) for c in ch], "P", np.round(P.p, 3).tolist(),
              "u", np.round(b["u"], 2).tolist(), "pitch", b["pitch"], flush=True)
        bb[KEY] = b
    return bb[KEY]


def touching(ctx):
    F = SQ.pad_forces(ctx, S, OBJ, DIG)
    return F["thumb"] >= 1.0 and max(F["index"], F["middle"]) >= 1.0


def close_q(ctx):
    sh = st(ctx)["shape"]
    return sh.q(sh.w - sh.over_m)


def hold(ctx):
    b = st(ctx)
    return b.get("q_hold") or {n: ctx.cmd.targets[n] for n in FH.hand_names(ctx.info, S)}


def measured(sk, ctx):
    b = st(ctx)
    b["q_hold"] = dict(sk.q)
    b["X"] = IH.measure(ctx, S, OBJ)
    print("FK squeeze", sk.reg.summary(), flush=True)


def cur_W(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    W = k.wrist(S); k.sync(ctx.obs["mj_qpos"])
    return W


def move_knots(dv_fn, n=2):
    def knots(ctx):
        W = cur_W(ctx)
        dv = np.asarray(dv_fn(ctx), float)
        ch = FH.chain(ctx, S, [Pose(W.p + dv * (i + 1) / n, W.R) for i in range(n)], [hold(ctx)] * n,
                      FH.keep_outs(ctx, S, finger_table_m=0.0))
        print("FK move errs_mm", [round(1e3 * float(c[1].pos_err_m), 1) for c in ch], flush=True)
        return [c[0] for c in ch]
    return knots


def steps(info, t0):
    if E("FK_GATE"):
        return [Step("fk_gate", Noop(), lane="gate", when=lambda c: c.t >= t0)]
    if E("FK_PROBE"):
        return [Step("fk_probe", Probe(), lane="probe", when=lambda c: c.t >= t0)]
    eff = {f"{S}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
    n = lambda s: f"{KEY}_{s}"
    out = [Step(n("reach"), FH.JointPath(S, lambda c: st(c)["knots"], T=g("FK_TR", 2.4), name=n("reach")), lane=S,
                when=lambda c: c.t >= t0),
           Step(n("close"), FK.LazyHandTo(S, close_q, T=1.2, efforts=eff, until=touching, name=n("close")), lane=S, after=n("reach")),
           Step(n("sq"), SQ.Squeeze(S, OBJ, DIG, target_N=g("FK_N", 6.0), on_done=measured, name=n("sq")), lane=S, after=n("close")),
           Step(n("lift"), FH.JointPath(S, move_knots(lambda c: g("FK_LIFT", 0.05) * UP), T=1.0, efforts=eff, hold_s=0.3, name=n("lift")),
                lane=S, after=n("sq")),
           Step("fk_mon", FK.Monitor(S, OBJ, KEY, every=0.5, T=g("FK_MONT", 12.0)), lane="fkmon", when=lambda c: c.t >= t0)]
    return out


from hoigenbench.skills.context import Skill, Status


class Probe(Skill):
    """Plan-time scan of thintool drag knots (ttl.pick_steps drag math) at the current state; prints errs per combo."""
    name = "fk_probe"
    claims = ()
    timeout_s = 600

    def start(self, ctx):
        import itertools, ttl as TT
        from hoigenbench.skills.context import Status
        tool = TT.FORK
        p, R = TT._pose(ctx, OBJ)
        fwd = R @ np.array([1.0, 0, 0])
        q = {nm: 0.0 for nm in FH.hand_names(ctx.info, S)}
        q.update({f"{S}_index_mcp_flex": 0.35, f"{S}_index_curl": 0.35, f"{S}_index_mcp_abd": 0.0})
        for f in ("middle", "ring", "little"):
            q.update({f"{S}_{f}_mcp_flex": 0.35, f"{S}_{f}_curl": 1.9, f"{S}_{f}_mcp_abd": 0.0})
        q.update({f"{S}_thumb_cmc_flex": 0.3, f"{S}_thumb_cmc_abd": 0.3, f"{S}_thumb_mcp_flex": 0.5, f"{S}_thumb_ip_flex": 0.5})
        hg = FH.HandGeo(ctx, S, q)
        ko = FH.keep_outs(ctx, S, finger_table_m=0.0)
        for yaw, ddir, dlen, dx, pitch in itertools.product(*J("FKP_GRID", "[[-40,-15,10],[-97,-75],[0.09],[-0.04,-0.065],[60,45]]")):
            psi = math.radians(yaw)
            Rz_ = np.array([[math.cos(psi), -math.sin(psi), 0], [math.sin(psi), math.cos(psi), 0], [0, 0, 1.0]])
            d_w = math.cos(math.radians(pitch)) * (Rz_ @ fwd) - math.sin(math.radians(pitch)) * UP
            Rw = FH.align(FH.unit(hg.tip["index"] - hg.knuckle), d_w, hg.little_knuckle - hg.knuckle, Rz_ @ R @ np.array([0, -1.0, 0]))
            tip0 = p + R @ np.array([dx, 0.0, 0.0024])
            a_ = math.radians(ddir); back = dlen * np.array([math.cos(a_), math.sin(a_), 0.0])
            P = lambda t: Pose(t - Rw @ hg.tip["index"], Rw)
            ch = FH.chain(ctx, S, [P(tip0 + 0.04 * UP), P(tip0), P(tip0 + 0.5 * back), P(tip0 + back)], [q] * 4, ko, iters=150)
            print("FKP yaw", yaw, "dir", ddir, "len", dlen, "dx", dx, "pitch", pitch, "errs",
                  [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        self.st = Status

    def step(self, ctx):
        return Status.DONE


class Noop(Skill):
    name = "noop"
    claims = ()

    def start(self, ctx):
        pass

    def step(self, ctx):
        return Status.DONE


# ---------------- scrape: ToolTipServo drives the fork tip along a path in the MEASURED plate frame ----------------
TIP_L = np.array([0.099, 0.0, 0.001])          # fork tip, fork frame (thintool FORK["tip"])


def plate_frame(c):
    o = c.scene.obj("plate")
    p, R = np.asarray(o.pos, float), np.asarray(o.R, float)
    n = R[:, 2]
    bc = np.array(J("SC_BINC", "[0.34, 0.16]"))
    dh = np.array([bc[0] - p[0], bc[1] - p[1], 0.0]); dh -= (dh @ n) * n; dh /= np.linalg.norm(dh)
    lh = np.cross(n, dh)
    return p, n, dh, lh


def sc_path(c):
    """Waypoints (s along the push, l lateral, h above the plate origin) + segment speeds, planned once from the scraps."""
    bb = c.blackboard
    if "sc_path" not in bb:
        p, n, dh, lh = plate_frame(c)
        pcs = list(c.info["constants"]["objects"]["scraps"]["pieces"])
        sl = []
        for nm in pcs:
            o = np.asarray(c.scene.obj(nm).pos, float) - p
            if abs(o @ n) < 0.05 and np.hypot(o @ dh, o @ lh) < 0.13:
                sl.append((float(o @ dh), float(o @ lh)))
        bands = J("SC_BANDS", "null")
        if bands is None:
            ls, bands, wid = sorted(v[1] for v in sl), [], g("SC_WID", 0.02)
            while ls:
                lo = ls[0]; bands.append(lo + 0.5 * wid); ls = [v for v in ls if v > lo + wid]
        h, hu, s1, back = g("SC_H", 0.027), g("SC_HU", 0.06), g("SC_S1", 0.16), g("SC_BACK", 0.03)
        o = c.scene.obj(OBJ)
        tip0 = np.asarray(o.pos, float) + np.asarray(o.R, float) @ TIP_L
        v1, v2 = J("SC_V1", "[0.0, -0.17, 0.03]"), J("SC_V2", "[-0.02, -0.07, 1.06]")
        wp = [("w", tuple(tip0), 0), ("w", tuple(tip0 + np.array(v1)), 0), ("w", (tip0[0] + v2[0], v2[1], v2[2]), 0)]
        for lb in bands:
            s0 = min([v[0] for v in sl if abs(v[1] - lb) < 0.03] + [0.0]) - back
            wp += [("p", (s0, lb, hu), 0), ("p", (s0, lb, h), 1), ("p", (s1, lb, h), 2), ("p", (s1, lb, hu), 1)]
        print("SC scraps (s,l) mm", [(round(1e3 * a), round(1e3 * b_)) for a, b_ in sl], "bands mm", [round(1e3 * v) for v in bands], flush=True)
        bb["sc_path"] = wp
    return bb["sc_path"]


def sc_target(c):
    bb = c.blackboard
    wp = sc_path(c)
    p, n, dh, lh = plate_frame(c)
    if "sc_t0" not in bb:
        bb["sc_t0"], bb["sc_seg"], bb["sc_u"] = c.t, 0, 0.0
    vs = (g("SC_VA", 0.08), g("SC_VD", 0.04), g("SC_VP", 0.05))
    i = bb["sc_seg"]
    W = lambda k: np.array(wp[k][1]) if wp[k][0] == "w" else p + wp[k][1][0] * dh + wp[k][1][1] * lh + wp[k][1][2] * n
    if i < len(wp) - 1 and (bb.get("sc_ok", False) or i > 0):
        L = max(1e-6, float(np.linalg.norm(W(i + 1) - W(i))))
        bb["sc_u"] += vs[wp[i + 1][2]] * c.dt / L
        if bb["sc_u"] >= 1.0:
            bb["sc_seg"], bb["sc_u"] = i + 1, 0.0
            i += 1
    if i >= len(wp) - 1:
        loc = W(len(wp) - 1); bb["sc_end"] = True
    else:
        loc = W(i) + min(bb["sc_u"], 1.0) * (W(i + 1) - W(i))
    tgt = loc
    R_t = None
    if E("SC_ROT") and i >= 2:
        pt = math.radians(g("SC_PITCH", 20)); yw = math.radians(g("SC_YAW", 0))
        ax = math.cos(yw) * lh - math.sin(yw) * dh                    # fork pointing along lh (away from the person), tip down
        xf = math.cos(pt) * ax - math.sin(pt) * n
        zf = math.sin(pt) * ax + math.cos(pt) * n
        R_t = np.column_stack([xf, np.cross(zf, xf), zf])
    return tgt, R_t


def sc_tip(c):
    o = c.scene.obj(OBJ)
    p, R = np.asarray(o.pos, float), np.asarray(o.R, float)
    tip = p + R @ TIP_L
    c.blackboard["sc_ok"] = c.blackboard.get("sc_ok", False) or (c.blackboard.get("sc_err", 1.0) < g("SC_TOL", 0.008))
    if "sc_t0" in c.blackboard:
        c.blackboard["sc_err"] = float(np.linalg.norm(sc_target_last(c) - tip)) if "sc_last" in c.blackboard else 1.0
    return tip, R


def sc_target_last(c):
    return c.blackboard["sc_last"]


def _target_rec(c):
    t, R = sc_target(c)
    c.blackboard["sc_last"] = t
    return t, R


def scrape2_steps(key, after):
    from _lib import tooltip as TTS
    eff = {f"{S}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
    q_hold = lambda c: c.blackboard[key]["q_hold"]
    end = lambda c: bool(c.blackboard.get("sc_end"))
    return [Step("sc_hand", FK.LazyHandTo(S, q_hold, T=0.2, efforts=eff, hold_until=lambda c: bool(c.blackboard.get("sc_released")),
                                          name="sc_hand", timeout_s=120.0), lane="Rh", after=after),
            Step("sc_tip", TTS.ToolTipServo(S, sc_tip, _target_rec, "sct", tol=g("SC_TOL", 0.008), gain=g("SC_GAIN", 4.0),
                                            v_max=g("SC_VMAX", 0.10), lead_max=g("SC_LEAD", 0.012), timeout_s=8.0, on_timeout="done",
                                            hold_until=end, hold_max_s=60.0, w_rot=g("SC_WROT", 0.3), name="sc_tip"), lane=S, after=after)]
