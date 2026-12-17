"""`e6_faucet_drain`: the faucet particle emitter (faucet_emitter.py) plus the sink's DRAIN
(tasks/wash_mug).

Why: a person washing a mug leaves the faucet running for tens of seconds (rinse, scrub, rinse); at the emitter's flow
(64-114 mL/s) that is 2-6 L, i.e. 1500-4500 particles of 1.4 mL piling up in the basin, and a plain emitter runs DRY
after its N particles while the lever is still open (the stream stops although the valve says it runs). A real basin
has an open drain: the water that reaches the basin floor runs off and leaves the room through the plumbing, exactly
as the faucet's water comes in through it. This builder adds that leg of the same declared plumbing mechanism.

    - name: faucet
      type: e6_faucet_drain
      on_table: [0.0, 0.535]
      params: {N: 300, drain_geoms: [table_basin_bottom]}    # + any faucet_emitter param

What it adds to faucet_emitter (everything else, the valve, the spout, the reservoir, the particles and the release
law Q(q), is faucet_emitter's code, unchanged and reused by subclassing)
* DRAIN (DrainEmitterHook.before_step): a released particle that has been in CONTACT with one of `drain_geoms` (the
  basin's floor) for `drain_delay_s` without a break is returned to its own parking cell in the sealed reservoir
  (qpos = the cell, qvel = 0) and becomes available to the faucet again. Contact, not a region test: water inside a
  mug, on the counter, on a hand or a sponge is never touched by the drain, only water lying on the basin floor.
  [C: model. A basin floor slopes to the strainer and an open kitchen drain carries ~0.4-0.6 L/s (1.5 in waste), far
  more than the faucet's 0.11 L/s, so no standing water collects; drain_delay_s 0.25 s [C] keeps the splash on the
  floor visible.]
* RELEASE ORDER: the lowest-index parked particle (a deterministic ring instead of faucet_emitter's one-way index), so
  N bounds the water IN THE SCENE at once, not the water a whole task may use. N = 300 (~420 mL in flight / in
  containers at once) is ample for a mug (an 11 oz mug holds ~325 mL; a 2-3 s rinse at 64-114 mL/s is 130-340 mL).

It never reads or writes anything but the lever's angle, the particles' qpos / qvel and the contact list (to see which
particles touch the drain geoms): no body state, no other object, no forces (audit rule "object mechanism hook":
fluid / particle plant physics that never pushes the body). A drained particle lies on the basin floor; it
can touch a mug standing there, and removing it is the water running off.

Logged (extra/): faucet_emitter's keys (<name>_q from the lever hook, _flow_mlps, _supplied_ml, _released = the
cumulative releases, _dry = 1 while no particle is parked, _waits) plus <name>_drained (cumulative) and
<name>_in_scene (particles out of the reservoir now). Hook state (accumulator, parked mask, contact counters, counts) is
in get_state / set_state, so a snapshot resumes bit for bit.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from .faucet_emitter import FaucetEmitterHook, build_faucet_emitter, flow_m3s

DRAIN = {"drain_geoms": [], "drain_delay_s": 0.25}


class DrainEmitterHook(FaucetEmitterHook):
    """faucet_emitter's release law + a contact drain that re-parks water lying on the basin floor."""

    def __init__(self, base: FaucetEmitterHook, park: np.ndarray, drain_geoms: list[str], delay_s: float):
        self.__dict__.update(base.__dict__)
        self.park = np.asarray(park, float)
        self.drain_geoms, self.delay_s = list(drain_geoms), float(delay_s)
        self._zero()

    def _zero(self):
        super()._zero()
        N = len(getattr(self, "pnames", []))
        self.out = np.zeros(N, bool)
        self.cnt = np.zeros(N, np.int64)
        self.nrel, self.ndrain = 0, 0

    def bind(self, model, data) -> None:
        import mujoco
        super().bind(model, data)
        self.delay_n = max(1, int(round(self.delay_s / float(model.opt.timestep))))
        self.pidx = np.full(model.ngeom, -1, np.int64)
        for i, nm in enumerate(self.pnames):
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm)
            for g in range(int(model.body_geomadr[b]), int(model.body_geomadr[b] + model.body_geomnum[b])):
                self.pidx[g] = i
        self.isdrain = np.zeros(model.ngeom, bool)
        for g in self.drain_geoms:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            if gid < 0:
                raise ValueError(f"e6_faucet_drain {self.name}: drain geom {g!r} not in the model")
            self.isdrain[gid] = True

    def _release_point(self, data) -> np.ndarray | None:
        pts = data.qpos[self.qxyz[self.out]] if self.out.any() else np.zeros((0, 3))
        base = self.top + self.axis * (self.r + 0.001)
        for j in range(6):                                   # faucet_emitter's golden-angle jitter, on the release count
            k = self.nrel * 6 + j
            a = 2.3999632297 * k
            s = self.rho * np.sqrt(((k * 0.6180339887) % 1.0))
            c = base + s * (np.cos(a) * self.e1 + np.sin(a) * self.e2)
            if not len(pts) or float(np.min(np.sum((pts - c) ** 2, axis=1))) >= self.clear2:
                return c
        return None

    def _drain(self, data) -> None:
        n = int(data.ncon)
        touch = np.zeros(len(self.out), bool)
        if n:
            g1 = np.asarray(data.contact.geom1[:n], np.int64)
            g2 = np.asarray(data.contact.geom2[:n], np.int64)
            for ga, gb in ((g1, g2), (g2, g1)):
                sel = self.isdrain[ga] & (self.pidx[gb] >= 0)
                touch[self.pidx[gb[sel]]] = True
        touch &= self.out
        self.cnt = np.where(touch, self.cnt + 1, 0)
        for i in np.flatnonzero(self.cnt >= self.delay_n):
            qa, da = int(self.qa[i]), int(self.da[i])
            data.qpos[qa:qa + 3] = self.park[i]
            data.qpos[qa + 3:qa + 7] = (1.0, 0.0, 0.0, 0.0)
            data.qvel[da:da + 6] = 0.0
            self.out[i] = False
            self.cnt[i] = 0
            self.ndrain += 1

    def before_step(self, model, data) -> None:
        self._drain(data)
        Q = flow_m3s(float(data.qpos[self.qv]), self.q_dead, self.q_full, self.Q_full)
        self.flow = Q
        dV = Q * float(model.opt.timestep)
        self.V_req += dV
        if self.out.all():
            return
        self.acc = min(self.acc + dV, self.backlog * self.v_p)
        v0 = max(Q / self.area, self.v_min)
        while self.acc >= self.v_p and not self.out.all():
            c = self._release_point(data)
            if c is None:
                self.n_wait += 1
                break
            i = int(np.flatnonzero(~self.out)[0])
            qa, da = int(self.qa[i]), int(self.da[i])
            data.qpos[qa:qa + 3] = c
            data.qpos[qa + 3:qa + 7] = (1.0, 0.0, 0.0, 0.0)
            data.qvel[da:da + 3] = v0 * self.axis
            data.qvel[da + 3:da + 6] = 0.0
            self.out[i] = True
            self.nrel += 1
            self.acc -= self.v_p

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_flow_mlps": self.flow * 1e6, f"{self.name}_supplied_ml": self.V_req * 1e6,
                f"{self.name}_released": float(self.nrel), f"{self.name}_dry": float(self.out.all()),
                f"{self.name}_waits": float(self.n_wait), f"{self.name}_drained": float(self.ndrain),
                f"{self.name}_in_scene": float(self.out.sum())}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"acc": self.acc, "flow": self.flow, "V_req": self.V_req, "n_wait": self.n_wait, "nrel": self.nrel,
                "ndrain": self.ndrain, "out": self.out.astype(int).tolist(), "cnt": self.cnt.tolist()}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self.acc, self.flow, self.V_req = float(state["acc"]), float(state["flow"]), float(state["V_req"])
        self.n_wait, self.nrel, self.ndrain = int(state["n_wait"]), int(state["nrel"]), int(state["ndrain"])
        self.out = np.asarray(state["out"], bool)
        self.cnt = np.asarray(state["cnt"], np.int64)


@register("e6_faucet_drain")
def build_e6_faucet_drain(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    params = dict(params or {})
    dr = {k: params.pop(k, v) for k, v in DRAIN.items()}
    if not dr["drain_geoms"]:
        raise ValueError(f"e6_faucet_drain {name}: params.drain_geoms (the basin floor geom names) is required")
    parts = build_faucet_emitter(name, params, ctx)
    base = next(h for h in parts.hooks if isinstance(h, FaucetEmitterHook))
    park = np.array([parts.init_qpos[nm][:3] for nm in base.pnames], float)
    hook = DrainEmitterHook(base, park, dr["drain_geoms"], dr["drain_delay_s"])
    parts.hooks = [hook if h is base else h for h in parts.hooks]
    c = parts.constants[name]
    c["emitter"] = {**c["emitter"], "type": "e6_faucet_drain",
                    "drain": {"geoms": list(dr["drain_geoms"]), "delay_s": float(dr["drain_delay_s"]),
                              "rule": "a released particle touching a drain geom for delay_s returns to its parking cell",
                              "release_order": "lowest-index parked particle (ring)"},
                    "extra_keys": list(c["emitter"]["extra_keys"]) + [f"{name}_drained", f"{name}_in_scene"]}
    return parts
