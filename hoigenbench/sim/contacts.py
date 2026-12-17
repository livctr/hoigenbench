"""Per-entity-pair contact records, aggregated over the physics steps of a control tick (CONTRACT.md section 6).

Each physics step: every active contact (data.contact) is mapped geom -> entity; contacts inside one entity and
between particles of one aggregate are dropped; the rest are kept with their normal force (efc_force of the contact's
normal row for elliptic cones, which equals mj_contactForce's; mj_contactForce for pyramidal cones), point, normal
(oriented from the lower to the higher entity index) and penetration depth (beyond the pair's overlap allowance:
a negative explicit-pair margin, selfcol v3: includemargin - dist for every geom type; beyond the seated soft tissue's
compression allowance, contact_model.SEAT_TISSUE_ALLOW_M, for a contact v3 pelvis / thigh collider against the seat
pan (its explicit seat-tissue pairs); plain depth otherwise and in body v2; `depth_raw` keeps the plain depth of every
contact). At the end
of the tick the pairs are reduced: force = summed normal force averaged over the tick's steps, point = force-weighted
mean, normal = force-weighted mean (unit), depth = the deepest penetration seen. Hook constraint contacts (a thread engagement) are
added as per-tick forces. Everything is vectorised: per step a handful of numpy ops on the (ncon,) arrays, per tick
one np.unique.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

MIN_RECORD_FORCE = 1e-3     # N: tick-averaged pairs below this (and not penetrating) are not recorded
MIN_RECORD_DEPTH = 1e-4     # m


@dataclass
class TickContacts:
    a: np.ndarray        # (K,) int  entity index, a < b
    b: np.ndarray        # (K,) int
    force: np.ndarray    # (K,) N, averaged over the tick's physics steps
    point: np.ndarray    # (K, 3)
    normal: np.ndarray   # (K, 3) unit, a -> b
    depth: np.ndarray    # (K,) m >= 0, beyond any allowance (see the module docstring)
    depth_raw: np.ndarray | None = None    # (K,) m >= 0, plain penetration (None: = depth)

    def __post_init__(self):
        if self.depth_raw is None:
            self.depth_raw = self.depth

    @classmethod
    def empty(cls) -> "TickContacts":
        z = np.zeros(0)
        return cls(np.zeros(0, np.int64), np.zeros(0, np.int64), z, np.zeros((0, 3)), np.zeros((0, 3)), z, z)

    def __len__(self) -> int:
        return len(self.a)

    def as_dicts(self, entities: list[str], min_force: float = 0.05) -> list[dict]:
        out = []
        for i in np.nonzero(self.force > min_force)[0]:
            out.append({"a": entities[self.a[i]], "b": entities[self.b[i]], "force": float(self.force[i]),
                        "point": self.point[i].copy(), "normal": self.normal[i].copy()})
        return out


class ContactAggregator:
    def __init__(self, model, geom_entity: np.ndarray, geom_group: np.ndarray, entities: list[str]):
        self.model = model
        self.ge = np.asarray(geom_entity, np.int64)
        self.gg = np.asarray(geom_group, np.int64)
        self.entities = list(entities)
        self.E = len(entities)
        self.ent_index = {n: i for i, n in enumerate(entities)}
        self.elliptic = model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        # selfcol v3 checks rest overlaps with an allowance (negative pair margin): such a contact only exists past
        # the allowance, so its depth counts from there: includemargin - dist, exact for every geom type in MuJoCo
        # 3.14 (2026-11-13 probe: an analytic pair reports dist = -D with margin -A; the convex collider, meshes and
        # ellipsoids, shrinks only the round geom by |margin| / 2 and reports dist = -(D + A) with margin -2A; both
        # give D - A). Until 2026-11-13 a mesh pair's allowance was zeroed here, which logged D + A. Body v2 has no
        # negative margins, so its logs are unchanged.
        # contact v3's seated soft tissue (contact_model.seat_tissue_pairs_xml: explicit pairs pelvis / thigh collider x
        # seat pan, recognised by SEAT_TISSUE_V3's / SEAT_TISSUE_BUTTOCKS_V3's solref / solimp): its depth counts beyond
        # SEAT_TISSUE_ALLOW_M, the physiological compression of the tissue under the ischial tuberosities, as a
        # selfcol-v3 pair's counts beyond its allowance. Only those pairs: the pelvis against the backrest, a thigh against the table, an object on the
        # lap log their full depth (until 2026-11-13 every pelvis / thigh contact with the static scene got 25 mm free:
        # 2026-11-13). Body v2 has no such pairs, so its logs are unchanged.
        self.ngeom = int(model.ngeom)
        self.seat_keys = self._seat_pairs(model)
        # flexes (cloth; MuJoCo >= 3.16 for table contact): a flex contact has geom -1 and flex >= 0 on that side; it
        # maps to the entity named like the flex (towel.py names its flex and its entity alike), else it is dropped.
        # None without flexes, so a scene without one takes exactly the old path.
        nflex = int(getattr(model, "nflex", 0) or 0)
        self.fe = None
        if nflex:
            self.fe = np.array([self.ent_index.get(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, f) or "", -1)
                                for f in range(nflex)], np.int64)
        self._f6 = np.zeros(6)
        self.begin()

    @staticmethod
    def _seat_pairs(model) -> np.ndarray:
        """Sorted keys min(g) * ngeom + max(g) of the seat-tissue explicit pairs (contact v3; none under v2)."""
        from .contact_model import SEAT_TISSUE_BUTTOCKS_V3, SEAT_TISSUE_V3
        if not model.npair:
            return np.zeros(0, np.int64)
        n = model.npair
        soft = np.zeros(n, bool)
        for tissue in (SEAT_TISSUE_V3, SEAT_TISSUE_BUTTOCKS_V3):
            sr = np.array([float(x) for x in tissue["solref"].split()])
            si = np.array([float(x) for x in tissue["solimp"].split()])
            soft |= np.all(np.isclose(model.pair_solref[:n], sr), axis=1) & np.all(
                np.isclose(model.pair_solimp[:n], si), axis=1)
        a, b = model.pair_geom1[:n][soft].astype(np.int64), model.pair_geom2[:n][soft].astype(np.int64)
        return np.unique(np.minimum(a, b) * model.ngeom + np.maximum(a, b))

    def begin(self) -> None:
        self._key, self._f, self._p, self._n, self._d, self._r = [], [], [], [], [], []
        self.nsteps = 0

    def add_step(self, model, data) -> None:
        """Accumulate the contacts of the physics step just taken (call after mj_step / mj_step2)."""
        self.nsteps += 1
        n = data.ncon
        if n == 0:
            return
        c = data.contact
        geom = c.geom
        adr = c.efc_address
        if self.fe is None:
            ea = self.ge[geom[:, 0]]
            eb = self.ge[geom[:, 1]]
            g1 = self.gg[geom[:, 0]]
            g2 = self.gg[geom[:, 1]]
        else:
            fl = c.flex
            side = lambda i: np.where(geom[:, i] >= 0, self.ge[np.maximum(geom[:, i], 0)],
                                      np.where(fl[:, i] >= 0, self.fe[np.maximum(fl[:, i], 0)], -1))
            ea, eb = side(0), side(1)
            g1 = np.where(geom[:, 0] >= 0, self.gg[np.maximum(geom[:, 0], 0)], -1)
            g2 = np.where(geom[:, 1] >= 0, self.gg[np.maximum(geom[:, 1], 0)], -1)
        ok = (adr >= 0) & (ea >= 0) & (eb >= 0) & (ea != eb) & ~((g1 >= 0) & (g1 == g2))
        if not ok.any():
            return
        idx = np.nonzero(ok)[0]
        ea, eb, adr = ea[idx], eb[idx], adr[idx]
        if self.elliptic:
            f = data.efc_force[adr].copy()
        else:
            f = np.empty(len(idx))
            for k, i in enumerate(idx):
                mujoco.mj_contactForce(model, data, int(i), self._f6)
                f[k] = self._f6[0]
        nrm = c.frame[idx, :3].copy()
        swap = ea > eb
        if swap.any():
            ea, eb = np.where(swap, eb, ea), np.where(swap, ea, eb)
            nrm[swap] *= -1.0
        self._key.append(ea * self.E + eb)
        self._f.append(f)
        self._p.append(c.pos[idx].copy())
        self._n.append(nrm)
        allow = np.minimum(0.0, c.includemargin[idx])                 # 0 unless a negative (allowance) margin
        tissue = 0.0
        if len(self.seat_keys):
            from .contact_model import SEAT_TISSUE_ALLOW_M
            ga, gb = geom[idx, 0].astype(np.int64), geom[idx, 1].astype(np.int64)
            seat = np.isin(np.minimum(ga, gb) * self.ngeom + np.maximum(ga, gb), self.seat_keys)
            tissue = np.where(seat, SEAT_TISSUE_ALLOW_M, 0.0)
        self._d.append(np.maximum(0.0, allow - c.dist[idx] - tissue))
        self._r.append(np.maximum(0.0, -c.dist[idx]))

    def finish(self, constraint_contacts=()) -> TickContacts:
        """Reduce the tick. `constraint_contacts`: (entity_a, entity_b, force, point, normal_a_to_b) per tick."""
        steps = max(self.nsteps, 1)
        keys, fs, ps, ns, ds, rs = (list(self._key), list(self._f), list(self._p), list(self._n), list(self._d),
                                    list(self._r))
        for (a, b, f, p, nv) in constraint_contacts:
            ia, ib = self.ent_index.get(a), self.ent_index.get(b)
            if ia is None or ib is None or ia == ib:
                continue
            nv = np.asarray(nv, float)
            if ia > ib:
                ia, ib, nv = ib, ia, -nv
            keys.append(np.array([ia * self.E + ib]))
            fs.append(np.array([float(f) * steps]))     # per-tick force: undo the averaging below
            ps.append(np.asarray(p, float).reshape(1, 3))
            ns.append(nv.reshape(1, 3))
            ds.append(np.zeros(1))
            rs.append(np.zeros(1))
        self.begin()
        if not keys:
            return TickContacts.empty()
        key = np.concatenate(keys)
        f = np.concatenate(fs)
        p = np.concatenate(ps)
        nv = np.concatenate(ns)
        d = np.concatenate(ds)
        r = np.concatenate(rs)
        uk, inv = np.unique(key, return_inverse=True)
        K = len(uk)
        F = np.bincount(inv, f, K)
        cnt = np.bincount(inv, None, K)
        FP = np.stack([np.bincount(inv, f * p[:, i], K) for i in range(3)], 1)
        PP = np.stack([np.bincount(inv, p[:, i], K) for i in range(3)], 1)
        FN = np.stack([np.bincount(inv, f * nv[:, i], K) for i in range(3)], 1)
        NN = np.stack([np.bincount(inv, nv[:, i], K) for i in range(3)], 1)
        Dm = np.zeros(K)
        np.maximum.at(Dm, inv, d)
        Dr = np.zeros(K)
        np.maximum.at(Dr, inv, r)
        pos = F > 1e-12
        point = np.where(pos[:, None], FP / np.where(pos, F, 1.0)[:, None], PP / cnt[:, None])
        nsum = np.where(pos[:, None], FN, NN)
        nn = np.linalg.norm(nsum, axis=1, keepdims=True)
        normal = nsum / np.where(nn > 0, nn, 1.0)
        force = F / steps
        keep = (force > MIN_RECORD_FORCE) | (Dm > MIN_RECORD_DEPTH)
        return TickContacts(a=(uk // self.E)[keep], b=(uk % self.E)[keep], force=force[keep], point=point[keep],
                            normal=normal[keep], depth=Dm[keep], depth_raw=Dr[keep])
