"""Wedge-free arm return: retrace the arm's own way in (file_bill).

A joint-space home from a flexed, adducted posture near the chest (hand-over, hand-to-mouth) swings the forearm into
the trunk and wedges there (file_bill: Chest-LeftForeArm 266 N for 10 s, hand never home). The way IN was already
contact-free, so record its MEASURED arm joints (the commanded ones lead the arm by the tracking lag; replayed backwards
they lag the other way and wedged the forearm on the belly at 340 N) and run them backwards as one smooth JointPath to the start posture.

    rec = Retrace("L")
    Step("L_reach", FH.JointPath("L", reach, T=1.8, gate=rec.gate), ...)       # record while going in
    Step("L_carry", FH.JointPath("L", carry, T=2.2, gate=rec.gate), ...)
    Step("L_home",  FH.JointPath("L", rec.knots(hand_q=OPEN), T=3.5), ...)    # reversed samples + the initial targets
"""
import numpy as np
from . import finehand as FH

LEGS = ("hip", "knee", "ankle", "toe")


class Retrace:
    def __init__(self, side, every_s=0.25, n_max=7, measured=True, lead=0, lead_joints=("clav", "shoulder")):
        self.lead, self.lead_joints = int(lead), tuple(lead_joints)
        self.measured = bool(measured)
        self.side, self.every_s, self.n_max, self.samples, self.t_last = side, float(every_s), int(n_max), [], -1e9
        self.times = []

    def _arm_names(self, ctx):
        return [n for n in ctx.info["actuator_names"] if n.startswith(self.side + "_")
                and not any(j in n for j in LEGS) and n.split("_")[1] not in FH.FINGERS]

    def gate(self, ctx):
        """Pass as JointPath(gate=...): records the arm joints every `every_s`; never slows the path."""
        if ctx.t - self.t_last >= self.every_s:
            self.t_last = ctx.t
            q = dict(FH.commanded(ctx, self._arm_names(ctx)))
            if self.measured:                    # the arm as it IS: the command leads it, and its reverse cuts the other way
                jn = {n: i for i, n in enumerate(ctx.info["joint_names"])}
                for a in ctx.info["actuators"]:
                    if a["name"] in q and a.get("kind") != "tendon" and a.get("target") in jn:
                        q[a["name"]] = float(ctx.obs["qpos"][jn[a["target"]]])
            self.samples.append(q); self.times.append(ctx.t)
        return 1.0

    def knots(self, hand_q=None, skip_last=1, pre=(), newest_t=None):
        """knots(ctx) for FH.JointPath: at most n_max recorded postures, newest first (the newest `skip_last` dropped: the
        arm is there already), then the episode's initial arm + hand targets. hand_q {joint: q} is held on the way.
        `pre`: clearing knots run first, each {joint-name substring: value} laid over the arm's current command (e.g.
        un-adduct the shoulder while the elbow stays flexed). `newest_t(ctx)`: drop samples recorded after that time (the
        part of the way in that the pre knots replace)."""
        def f(ctx):
            init = ctx.info["init_targets"]
            hq = dict(hand_q or {})
            names = self._arm_names(ctx) + list(hq)
            home = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
            tn = None if newest_t is None else float(newest_t(ctx))
            s = [q for q, t in zip(self.samples, self.times) if tn is None or t <= tn][::-1]
            cur = dict(FH.commanded(ctx, self._arm_names(ctx)))
            pres = []
            for ov in pre:
                cur = {n: next((float(v) for k, v in ov.items() if k in n), q) for n, q in cur.items()}
                pres.append(dict(cur))
            if self.lead:                        # proximal joints run `lead` samples ahead: un-adduct, THEN extend the elbow
                prox = lambda n: any(k in n for k in self.lead_joints)
                s = [{n: (s[min(i + self.lead, len(s) - 1)][n] if prox(n) else v) for n, v in q.items()} for i, q in enumerate(s)]
            else:
                s = s[skip_last:]
            if len(s) > self.n_max:
                s = [s[i] for i in np.linspace(0, len(s) - 1, self.n_max).round().astype(int)]
            ctx.mark(skill="retrace", side=self.side, recorded=len(self.samples), knots=len(pres) + len(s) + 1)
            return [dict(q, **hq) for q in pres + s] + [home]
        return f
