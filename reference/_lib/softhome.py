"""softhome (2026-11-24): soft landing for the library Home (opt-in; the library Home is untouched).

Why: a seated Home's last leg ("home_down") is a straight wrist path from ~0.5 m above the lap down to the rest pose,
10 cm in front of the chest, followed per tick by the IK with the rest-posture pull and the trunk keep-out fighting each
other: the arm flails on the way down (pack_handbag: wrist x 0.16 -> 0.07 -> 0.13 -> 0.16 m within 0.5 s, shoulder
abduction 50 -> 4 -> 16 -> -10 deg) and taps the trunk (Hand-Hips 77 N, Thumb3-Leg 84 N, Arm-Chest 106 N). Playing that
leg 2.5-4x slower with a clearance at its end did NOT help (dev runs: 79-133 N): it is the per-tick
IK, not the speed.

SoftHome(side, ..., join=0.0, land_T=1.6, bump=None) is Home, bit-identical (gate, withdraw, up, back behind the table
edge) until the down leg starts (t_nom + join * (t_end - t_nom)). From there the arm (and the trunk, with trunk=True)
goes to the rest targets in JOINT space: a quintic that starts with the commanded joint velocity of that tick (no
stop, no jump) and ends at rest with zero velocity and acceleration after land_T s. No per-tick IK in the landing.
bump={"shoulder_abd": 0.15}: an extra joint offset (rad, substring match on the actuator name), zero at both ends and
largest mid-way, e.g. to swing the upper arm clear of the chest. The hand relaxes on Home's own schedule.
The step ends ON the rest targets (hands-home items unchanged). Event: skill "home", event "soft_land".
Check the swept path once in sim (tools/trunk_contacts.py): a joint-space arc is not collision-checked.
"""
from __future__ import annotations

from hoigenbench.skills.context import Status
from hoigenbench.skills.reach import Home, ArmDriver, FINGERS, write, blend, commanded
from hoigenbench.skills import motion as M


class SoftHome(Home):
    def __init__(self, side, T=None, *a, join: float = 0.0, land_T: float = 1.6, bump=None, **kw):
        super().__init__(side, T, *a, **kw)
        self.join, self.land_T, self.bump = float(join), float(land_T), dict(bump or {})
        self.timeout_s = float(self.timeout_s) + self.land_T + 2.0
        self._t_j = self._q_prev = self._q_now = self._land = None

    def _start_move(self, ctx) -> None:
        super()._start_move(ctx)
        self._t_j = float(self.t_nom) + self.join * (float(self.t_end) - float(self.t_nom))
        self.t_expected_end = self._t_j + self.land_T
        self._q_now = commanded(ctx, self.rest_names)

    def step(self, ctx):
        if self._gated or self._t_j is None or ctx.t < self._t_j:
            st = super().step(ctx)                       # Home itself (may open the gate and plan in this tick)
            if self._t_j is not None:
                self._q_prev, self._q_now = self._q_now, commanded(ctx, self.rest_names)
                self._t_prev = float(ctx.t)
            return st
        s, t = self.side, float(ctx.t)
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        if self._land is None:
            q0 = commanded(ctx, self.rest_names)
            dt = max(float(ctx.dt), 1e-6)
            qp = self._q_prev or q0
            v0 = {n: (self._q_now[n] - qp[n]) / dt for n in q0} if self._q_now else {n: 0.0 for n in q0}
            self._land = (t - dt, q0, v0)
            drv.mode, drv.wrist_cmd, drv.track = None, None, None      # the next arm skill re-reads the commanded wrist
            ctx.mark(skill=self.name, side=s, event="soft_land", t_join=round(t, 3), land_T=self.land_T,
                     v0_max=round(max(abs(v) for v in v0.values()), 3))
        tj, q0, v0 = self._land
        u = min(1.0, max(0.0, (t - tj) / self.land_T))
        a = u * u * u * (10 - 15 * u + 6 * u * u)                       # position blend
        h = (u - 6 * u ** 3 + 8 * u ** 4 - 3 * u ** 5) * self.land_T    # initial-velocity term
        b = 16.0 * u * u * (1 - u) * (1 - u)
        q = {n: q0[n] + a * (self.q_rest[n] - q0[n]) + h * v0[n] for n in q0}
        for k, v in self.bump.items():
            for n in q:
                if k in n:
                    q[n] += b * float(v)
        write(ctx, q)
        u_h = M.minjerk((t - self.t0) / max(self.t_end - self.t0, 1e-3))
        write(ctx, blend(self.q_h0, self.q_h1, u_h))
        for f in FINGERS:
            ctx.cmd.effort(f"{s}_{f}", self.grip)
        ctx.cmd.stiff(f"{s}_arm", 1.0)
        return Status.DONE if (u >= 1.0 and u_h >= 1.0) else Status.RUNNING
