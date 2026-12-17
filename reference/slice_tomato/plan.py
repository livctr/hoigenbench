"""slice_tomato reference (task v4, 2026-12-07; later + L hold and cuts); was E1-E4 only (tomato onto the board, knife taken from the
knife slot and held edge-down); the steadying hold, the cuts, the knife lay-down and the homes are NOT built.
Stages (lanes): L tomato pinch pick + place (tomato.py, an earlier draft) -> L home -> trunk back to its start (TrunkTo) ->
R ToolFist pick of the knife handle from the slot (knife.py stages) -> lift -> edge-down hold (kept).
Order matters: the tomato skill leans the trunk; a knife held or reached during the lean is knocked.
Dev knobs: env ST (tomato), H9 (knife)."""
import importlib.util
import sys
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def _load(name, p):
    s = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


TP = _load("slice_tomato_tomato", HERE / "tomato.py")
KP = _load("slice_tomato_knife", HERE / "knife.py")
# 12-07: the cut stage knobs: L light top pinch hold, 4 force-limited sawing cuts aligned per cut
# with the tomato's lattice axis (blade angle clamped to the R arm's reachable 0-35 deg), tomato 6 cm nearer on the board.
KP.SP.update({"cut": 1, "keep": 0, "hold": 0.5, "psi_auto": 1, "tframe": 1, "psi_min": 0, "psi_max": 35, "Tc": 6, "Tp_": 1.8, "lhold": 1,
              "offs": [0.02, 0.008, -0.004, -0.016], "h_after": "k_lift",
              "lay": [0.07, 0.22, 0.781, 145, 0], "lyaws": [145, 130], "flat_c": 0.985, "lup": 0.10})
TP.SP.update({"cut_xy": [-0.09, 0.20], "h": {"notrunk": 1, "along": -0.024, "depth": 0.012, "wfac": 0.77, "open": 0.015, "shut": -0.002,
                                              "eff": 0.12, "via": [0.0, -0.2, 0.12], "T": [2.4, 0.6]}})
TP.SP["h"].update({"claw": 1, "along": -0.016, "F": 3.0, "hold_s": 70})       # 12-07: CLAW hold
KP.SP.update({"offs": [0.02475, 0.0165, 0.0, -0.00825]})                          # cuts on lattice interfaces (k * 4.125 mm)
# 12-07 (task v6): rolled "over the top" fist (gam 50, rho 50) taken from the angled dock; blade along the forearm
# (psi 65 = the tomato slab axis after the L place); 4 cuts on slab planes 8.25 mm apart, far end first; knife laid edge-first (roll 50).
KP.SP.update({"gam": 45, "phi": -160, "edge_pt": [0.0, 0.22], "rho": 50, "psi": 65, "psi0": 65, "psi_max": 90, "offs": [0.020625, 0.012375, 0.004125, -0.004125],
              "lay": [0.07, 0.22, 0.777, 150, 0], "lyaws": [150, 125], "rolls": [50.0], "lhome": "jh", "lift_n": 0.025})
TP.SP.update({"theta": 155.0, "t_pinch": {"depth": 0.034, "across": ["y"], "u_az": 90.0}})
KP.SP.update({"s_mid": 0.13, "saw": 0.05})   # cut 3 cm nearer the blade tip (the hand stays back), shorter saw
# 12-08: L FINGERTIP-FORWARD PRESS hold (whole hand >= 9 mm behind each cut plane, stepped back per slice); cuts on lattice interfaces
# k = 6, 3, 1, -2 (the root slab 0..4.1 mm stays with the held part until the last cut)
KP.SP.update({"offs": [0.02475, 0.012375, 0.004125, -0.00825]})
# kept the earlier cut set (the best tested; planning the knife back by one interface tipped the tomato). Measured: each blade
# lands one interface beyond its plane (separated 24.75 / 16.5 / 8.25 / 0); the first slice (24.75) is outside the rubric footprint.
TP.SP["h"].update({"claw": 0, "press": {"groups": [[0], [1], [2], [3]], "aim": 1, "clear": 0.009, "gapA": 0.015, "dB": 0.025, "back": 0.6}})   # press hovers 15 mm, force-path stroke tilted back (task v6 flat patch)
# 12-08 (task v8): pinned defaults (L pinch az 100 + landing; ONE L hold for cuts 3 + 4; knife-pick offset, clavicle cost at the pick, via from the default chain, slower lay / home)
PIN_STP = '{"t_pinch": {"depth": 0.034, "across": ["y"], "u_az": 100.0}, "cut_xy": [-0.0954, 0.1952], "theta": 151.2}'
PIN_STPR = '{"groups": [[0], [1], [2, 3]]}'
PIN_H9X = '{"g_off": {"dp": [-0.0009, 0.00162, -0.00072], "rv": [0.012, 0.0066, 0.012]}, "Tl": [2.4, 0.6, 1.4, 2.1], "pick_jcc": 60, "pick_jcc_novia": 2}'
TP.SP.update(json.loads(os.environ.get("STP", PIN_STP)))               # dev: tomato knob overrides
TP.SP["h"].update(json.loads(os.environ.get("STH", "{}")))          # dev: L hold knob overrides
TP.SP["h"]["press"].update(json.loads(os.environ.get("STPR", PIN_STPR)))   # dev: L press knob overrides (groups = cuts served by one hold)
KP.SP.update(json.loads(os.environ.get("H9X", PIN_H9X)))
TP.SP["h"]["offs"] = list(KP.SP.get("hoffs") or KP.SP["offs"])
KP.SP.update(json.loads(os.environ.get("H9X", PIN_H9X)))               # dev: knife knob overrides
# 12-08 (task v7): knife laid 5 cm nearer (lay 0.06 / 0.18, yaw 135 / 120) with rhythm + an elbow comfort zone in the lay solves
# (before: R elbow < 30 deg 52.9-56.0 s; after: elbow 54-58 deg, 93.134). Env S11E (dev) replaces these defaults.
SE_DEFAULT = json.loads('{"H9X": {"lay": [0.06, 0.18, 0.777, 135, 0], "lyaws": [135, 120]}, "lay": {"rhy": 1, "elb": [40, 150], "cw": 0.001}, "rhy": 1, "cz": {"elbow_flex": [50, 110], "shoulder_rot": [-75, 40], "shoulder_abd": [-20, 45]}, "cw": 0.003, "until": "k_reach", "t_kw": {"trunk_hold": {"pick": {"Spine1_flex": 0.302, "Spine2_flex": 0.04, "Chest_flex": 0.014}, "place": {"Spine1_flex": 0.302, "Spine2_flex": 0.04, "Chest_flex": 0.014}}}, "rhome": "jh", "thome": "jh"}')   # pinned knobs (was the lay knobs only)
SE = {**json.loads(os.environ.get("S11E", json.dumps(SE_DEFAULT)))}   # dev knobs: rhy (rhythm + clavicle joint cost jcc), elb (elbow_flex comfort zone, cw)
KP.SP.update(SE.get("H9X", {}))                       # knife knob overrides via S11E
TP.SP["t_kw"] = {**TP.SP.get("t_kw", {}), **SE.get("t_kw", {})}   # L pick-place kwargs (e.g. trunk_hold lean)
from _lib import finehand as FH  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.reach import TrunkTo  # noqa: E402


def ctx_open_L(ctx):
    S = TP.PP.PinchShape.of(ctx, "L", level=True)
    return S.q(0.08, fingers=3)


class Policy(KP.Policy):
    def build(self, info, ctx):
        def _dflt(c, d):        # IK defaults for a window of steps (d None = clear)
            for k_ in ("rhythm", "joint_cost", "comfort"):
                c.kin.solve_defaults.pop(k_, None)
            if not d:
                return
            if d.get("rhy"):
                c.kin.solve_defaults["rhythm"] = d["rhy"] if isinstance(d["rhy"], dict) else True
            if d.get("jcc"):
                c.kin.solve_defaults["joint_cost"] = {"clav_elev": float(d["jcc"]), "clav_prot": float(d["jcc"])}
            if d.get("elb"):
                c.kin.solve_defaults["comfort"] = {"joints": ("forearm_pron", "wrist_flex", "wrist_dev", "elbow_flex"),
                                                   "w": float(d.get("cw", 3e-4)), "zone_deg": {"elbow_flex": tuple(d["elb"])}}
            if d.get("cz"):     # comfort zones for any arm joints {suffix: [lo, hi]} (steers the IK branch: elbow bent, shoulder rotation off its stop)
                c.kin.solve_defaults["comfort"] = {"joints": tuple(d["cz"]) if d.get("cz_only") else tuple(dict.fromkeys(("forearm_pron", "wrist_flex", "wrist_dev") + tuple(d["cz"]))),
                                                   "w": float(d.get("cw", 3e-4)), "zone_deg": {k_: tuple(v_) for k_, v_ in d["cz"].items()}}

        def _wrap(steps_, name, d):
            for s_ in steps_:
                if s_.name == name and hasattr(s_.skill, "knots_fn"):
                    f0 = s_.skill.knots_fn
                    s_.skill.knots_fn = (lambda f0_: (lambda c: (_dflt(c, d), f0_(c))[1]))(f0)
                    return True
            raise KeyError(name)
        if SE.get("from", "build") == "build":
            _dflt(ctx, SE)
        ks = KP.build(ctx, info)
        ts = TP.tomato_steps(ctx, info)
        ts.append(Step("trunk_home", TrunkTo(joints=("_flex", "_rot", "_lat"), T=1.5), lane="trunk", after="tom_home"))
        ks[0].after = KP.SP.get("k_after", "trunk_home")
        if KP.SP.get("lhold"):          # L fingertip hold of the tomato (tomato.py hold_steps), the cuts wait for it
            hs = TP.hold_steps(ctx, info)
            hs[0].after = KP.SP.get("h_after", "trunk_home")
            if TP.SP["h"].get("press") is not None:   # press hold i ends when cut i is done; the hand steps back while the knife goes to its next pre-pose; cut i waits for hold i
                done = lambda n_: (lambda c: self.ex is not None and n_ in self.ex.state and self.ex.state[n_].status in ("done", "failed", "skipped"))
                gr = TP.PRESS["groups"]
                for j, g_ in enumerate(gr):
                    hs[2 * j + 1].skill.until = done(f"cut{g_[-1]}")
                for j_, d_ in (SE.get("hs_delay") or {}).items():   # the L hand steps back only d_ s after the knife started lifting out of the last kerf (the hand holds the fruit while the blade leaves)
                    cpn = f"cp{gr[int(j_)][0]}"
                    hs[2 * int(j_)].when = (lambda n_, dd: (lambda c: self.ex is not None and n_ in self.ex.state and self.ex.state[n_].t_start is not None and c.t - self.ex.state[n_].t_start >= dd))(cpn, float(d_))
                ts += hs
                first = {f"cut{g_[0]}": f"h_step{j}" for j, g_ in enumerate(gr) if j > 0}
                for s_ in ks:
                    if s_.name == "cp0":
                        s_.after = "h_reach"
                    elif s_.name in first:
                        s_.after = first[s_.name]
            else:
              if TP.SP["h"].get("claw") and TP.SP["h"].get("rel_set", 1):   # the claw lets go when the knife is being laid down
                hs[1].skill.until = lambda c: KP.ST.get("phase") == "set"
              ts += hs
              for s_ in ks:
                if s_.name == "cp0":
                    s_.after = "h_reach" if TP.SP["h"].get("claw") else "h_close"
            if KP.SP.get("lay"):        # L lets go after the last cut and goes home
                nc = len(KP.SP.get("offs", [0.0])) - 1
                ts += [Step("h_open", FH.HandTo("L", ctx_open_L(ctx), T=0.6, name="h_open"), lane="L", after=f"cut{nc}"),
                       Step("h_up", JH.JointHome("L", T=2.2, retreat="up", retreat_m=0.07, retreat_T=0.6, scene=("tomato",)) if KP.SP.get("lhome") == "jh"
                            else TP.Home("L", T=1.8), lane="L", after="h_open")]
        if SE.get("rhome") == "jh":     # R home after the lay = JointHome (retreat up, blended) instead of Home (its lift-out snapped the wrist 14 cm in 0.1 s: 2.1 m/s)
            for s_ in ks:
                if s_.name == "k_home":
                    s_.skill = JH.JointHome("R", T=float(SE.get("rhome_T", 2.2)), retreat="up", retreat_m=0.07, retreat_T=0.6, scene=("knife",))
        if SE.get("thome") == "jh":     # L home after the tomato place = JointHome (landing on the lap without pressing into the hip)
            for s_ in ts:
                if s_.name == "tom_home":
                    s_.skill = JH.JointHome("L", T=float(SE.get("thome_T", 2.0)), retreat="up", retreat_m=0.07, retreat_T=0.6, scene=("tomato",))
        if SE.get("from", "build") != "build":
            _wrap(ks + ts, SE["from"], SE)
        if SE.get("until"):
            _wrap(ks + ts, SE["until"], None)
        for w2 in SE.get("win2", []):   # extra IK-default windows [{"from": step, ...defaults}] (e.g. the 4th cut: R shoulder rotation kept off its stop)
            _wrap(ks + ts, w2["from"], w2 if w2.get("on", 1) else None)
        if SE.get("lay"):
            _wrap(ks + ts, "k_lay", SE["lay"])
        return Plan(*(ks + ts))
