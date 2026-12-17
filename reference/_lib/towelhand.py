"""towelhand: a towel-holding hand wiping the OUTSIDE of a round vessel at stations round its wall (2026-12-12).
Opt-in: a new module; it reuses clothgrip (Geo, StrokeLoad, pair_force) and finehand and changes nothing else.
STATUS: EXPERIMENTAL.

What a person does: the towel is in the hand (here clothgrip's fist: the cloth leaves it on the palm side), the other hand
keeps the vessel still (or turns it); the towel hand comes to the wall from OUTSIDE with the cloth face first (palm-in),
presses, rubs a little up / down and along the wall, backs off the way it came, and goes to the next place. It never
drags the cloth round the wall or over the rim (dev runs: the towel leaves the fist, or the bare hand leads).

Pieces (all read info / obs / ctx.kin only; no simulator state):
  palm_in(G, radial_w, roll_deg=0, tilt_deg=0)   wrist rotation: the palm normal G.n faces the wall (-radial), the hand
                                                 rolled about it (0 = thumb up, +90 = fingers down, -90 = fingers up)
  face_pose(G, R, pt_w)                          wrist Pose putting the fist's working face (G.knock) on a world point
  wall_point(p, Rp, dims, az, z, off)            world point `off` outside the outer wall (pan frame az deg, height z)
  scan(ctx, side, G, hand_q, ko, ...)            per azimuth: best (IK error mm, roll) over rolls -> reachable stations
  Coverage(rubric_module, pot_constants)         the rubric's own patch layout; update(ctx) marks OUTSIDE patches that
                                                 have a cloth vertex on them while a hand-cloth contact point within the
                                                 press radius lies on the patch's side of the wall (honest; = rubric v6)
  StationWipe(...)                               Skill (lane <side>): CG.StrokeLoad over a list of stations: approach ->
                                                 n press strokes (zig-zag up / down and +/- daz along the wall, the press
                                                 depth servoed on the wall force) -> retreat; skips unreachable stations.
Blackboard: <key>_th_cov (covered outside patch indices), <key>_th_rows (per station: az, roll, ik mm, N, new patches).
"""
import math

import numpy as np

from hoigenbench.skills.kin import Pose

from . import clothgrip as CG
from . import finehand as FH
from . import pour as PL


def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def palm_in(G, radial_w, roll_deg=0.0, tilt_deg=0.0):
    """Wrist rotation (3x3): the palm normal G.n on -radial (tilted tilt_deg up, to meet a wall that leans out), the
    index -> little axis G.lat on world down turned roll_deg about the palm normal."""
    u = _unit(radial_w)
    t = math.radians(tilt_deg)
    n_w = _unit(-math.cos(t) * u + math.sin(t) * np.array([0.0, 0.0, 1.0]))
    lat0 = _unit(np.array([0.0, 0.0, -1.0]) - n_w * float(n_w[2] * -1.0))
    lat_w = PL.rot_about(n_w, math.radians(roll_deg)) @ lat0
    return FH.frame(G.n, n_w, G.lat, lat_w)


def face_pose(G, R, pt_w):
    return Pose(np.asarray(pt_w, float) - R @ G.knock, R)


def wall_point(p, Rp, dims, az_deg, z, off):
    """World point `off` m outside the outer wall at pan-frame azimuth az_deg, height z over the base; and the world
    radial unit vector there."""
    r_bot, r_top, H = dims
    a = math.radians(az_deg)
    u = np.array([math.cos(a), math.sin(a), 0.0])
    r = r_bot + (r_top - r_bot) / H * z + off
    return p + Rp @ (r * u + np.array([0.0, 0.0, z])), _unit(Rp @ u)


def scan(ctx, side, G, hand_q, ko, p, Rp, dims, azs, z, off=0.03, rolls=(0.0, 45.0, 90.0, -45.0), tilt_deg=0.0, tol_mm=12.0):
    """{az: (err mm, roll)}: the roll with the smallest IK error of the palm-in face pose at each azimuth (the first
    roll within tol_mm wins: rolls are listed most natural first)."""
    out = {}
    for az in azs:
        pt, u = wall_point(p, Rp, dims, az, z, off)
        best = None
        for roll in rolls:
            sol = FH.solve(ctx, side, face_pose(G, palm_in(G, u, roll, tilt_deg), pt), hand_q, ko, restarts=False)
            e = float(getattr(sol, "pos_err_true_m", sol.pos_err_m)) * 1e3
            if best is None or e < best[0] - 1e-9:
                best = (e, roll)
            if e <= tol_mm:
                best = (e, roll)
                break
        out[float(az)] = (round(best[0], 1), best[1])
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return out


class Coverage:
    """Honest outside coverage with the rubric's own patch layout and thresholds (rb = the task's rubric module:
    pot_geometry, pot_patches, press_side, D_TOUCH_M, SIDE_MIN_M, R_PRESS_M)."""

    def __init__(self, rb, pot_const, side="R", cloth="towel", which="out"):
        self.rb, self.g = rb, rb.pot_geometry(pot_const)
        self.c, self.n = rb.pot_patches(self.g)[which]
        self.which, self.cloth = which, cloth
        self.hand = CG.SIDE_NAME[side] + "Hand"
        self.done = np.zeros(len(self.c), bool)

    def update(self, ctx, p, Rp):
        pts = [np.asarray(c["point"], float) for c in ctx.obs["contacts"]
               if (c["a"] == self.cloth and c["b"].startswith(self.hand)) or (c["b"] == self.cloth and c["a"].startswith(self.hand))]
        if not pts:
            return 0
        P = (np.asarray(pts) - p) @ Rp                                  # pot frame
        P = P[self.rb.press_side(self.g, P, self.which)]
        if not len(P):
            return 0
        todo = ~self.done & (np.linalg.norm(self.c[:, None, :] - P[None], axis=-1) <= self.rb.R_PRESS_M).any(1)
        if not todo.any():
            return 0
        V = (CG.cloth_verts(ctx, self.cloth) - p) @ Rp
        d = V[None] - self.c[todo][:, None, :]
        hit = ((np.linalg.norm(d, axis=-1) <= self.rb.D_TOUCH_M) & (np.einsum("pvi,pi->pv", d, self.n[todo]) >= self.rb.SIDE_MIN_M)).any(1)
        idx = np.flatnonzero(todo)[hit]
        self.done[idx] = True
        return len(idx)

    def count(self):
        return int(self.done.sum())


class StationWipe(CG.StrokeLoad):
    """Palm-in press-and-rub at stations round a vessel's outer wall (lane <side>). stations: pan-frame azimuths (deg) or
    None = every reachable azimuth of `azs` from scan(). frame_fn(ctx) -> (p, Rp) of the vessel; dims = (r_bot, r_top, H);
    G = clothgrip.Geo of the towel fist; hand_q = the fist posture kept. Each station: approach (above-outside ->
    outside -> on the wall), n_rub strokes (zig-zag over the wall height and +/- daz along it, palm kept facing the
    axis), retreat. The press depth is servoed per stroke on the wall force (N_goal); it restarts at d0 per station."""
    name = "towel_stations"

    def __init__(self, side, key, G_fn, hand_q_fn, frame_fn, dims_fn, *, wall, cloth, stations=None, azs=tuple(range(0, 360, 30)),
                 rolls=(0.0, 45.0, 90.0, -45.0), tilt_deg=0.0, tol_mm=15.0, z_frac=(0.25, 0.75), daz=20.0, n_rub=3, off_out=0.07,
                 up_out=0.08, T_move=1.6, T_rub=1.4, N_goal=(3.0, 8.0), d0=0.0, d_max=0.025, ko=None, cov=None, max_stations=8,
                 min_gap=45.0, via_w=(), R_fn=None, **kw):
        CG.StrokeLoad.__init__(self, side, key, self._strokes, {}, wall=wall, cloth=cloth, T_total=1e6, T_stroke=T_rub, N_goal=N_goal,
                               d0=d0, d_max=d_max, ko=ko, stop_on_lost=kw.pop("stop_on_lost", True), name=kw.pop("name", None))
        self.G_fn, self.hand_q_fn, self.frame_fn, self.dims_fn = G_fn, hand_q_fn, frame_fn, dims_fn
        self.stations, self.azs, self.rolls, self.tilt, self.tol = stations, tuple(azs), tuple(rolls), tilt_deg, tol_mm
        self.z_frac, self.daz, self.n_rub, self.off_out, self.up_out = z_frac, daz, int(n_rub), off_out, up_out
        self.T_move, self.T_rub, self.d0, self.cov = T_move, T_rub, d0, cov
        self.max_stations, self.min_gap = int(max_stations), float(min_gap)
        self.R_fn = R_fn        # optional: ctx -> wrist rotation KEPT at every station (the hold's own orientation: a re-oriented
        #                         fist let the towel go); the station is then where the wall faces that palm
        self.via_w = [np.asarray(v, float) for v in via_w]      # world offsets from the vessel origin: the face's way to station 0

    # ---- plan
    def _pick(self, ctx):
        p, Rp = self.frame_fn(ctx)
        dims = self.dims_fn(ctx)
        if self.R_fn is not None:                       # kept orientation: the one station where the wall faces the palm
            n_p = Rp.T @ (np.asarray(self.R_fn(ctx), float) @ self.G.n)
            az = math.degrees(math.atan2(-n_p[1], -n_p[0])) % 360.0
            azs = [az + d for d in (self.stations or [0.0])]         # stations = offsets (deg) from that azimuth
            self.plan = [(a, 0.0) for a in azs]
            print("TOWELHAND KEEP az", [round(a, 1) for a in azs], flush=True)
            ctx.mark(skill=self.name, event="plan", stations=[[a, 0.0] for a in azs])
            return
        tab = scan(ctx, self.side, self.G, self.hand_q, self._ko(ctx), p, Rp, dims, self.stations or self.azs, 0.5 * dims[2],
                   rolls=self.rolls, tilt_deg=self.tilt, tol_mm=self.tol)
        print("TOWELHAND SCAN az: (err mm, roll)", tab, flush=True)
        ok = [(az, e, r) for az, (e, r) in tab.items() if e <= self.tol]
        if self.stations is None:                       # spread: walk the reachable azimuths, keep those >= min_gap apart
            keep = []
            for az, e, r in sorted(ok):
                if all(min(abs(az - k[0]), 360.0 - abs(az - k[0])) >= self.min_gap for k in keep):
                    keep.append((az, e, r))
            ok = keep[:self.max_stations]
        self.plan = [(az, r) for az, e, r in ok]
        ctx.mark(skill=self.name, event="plan", stations=[[a, r] for a, r in self.plan], scan={str(k): list(v) for k, v in tab.items()})

    def _ko(self, ctx):
        return self.ko(ctx) if callable(self.ko) else (self.ko if self.ko is not None else FH.keep_outs(ctx, self.side, table=True))

    def _R(self, ctx, u, roll):
        return np.asarray(self.R_fn(ctx), float) if self.R_fn is not None else palm_in(self.G, u, roll, self.tilt)

    def _pose(self, ctx, az, roll, z, off):
        p, Rp = self.frame_fn(ctx)
        pt, u = wall_point(p, Rp, self.dims_fn(ctx), az, z, off)
        return face_pose(self.G, self._R(ctx, u, roll), pt)

    def _strokes(self, ctx, depth, i):
        """Stroke i of the flat list [per station: in, rub x n_rub, out]."""
        per = self.n_rub + 2
        k, j = divmod(i, per)
        az, roll = self.plan[k]
        H = self.dims_fn(ctx)[2]
        z_lo, z_hi = self.z_frac[0] * H, self.z_frac[1] * H
        if j == 0:                                       # approach: above-outside, outside at mid height, on the wall
            self.depth = self.d0
            self.T_stroke = self.T_move
            via = []
            if k == 0 and self.via_w:                    # round the vessel, clear of its rim (the cloth must not drag over it)
                p, Rp = self.frame_fn(ctx)
                R = self._R(ctx, wall_point(p, Rp, self.dims_fn(ctx), az, 0.0, 0.0)[1], roll)
                via = [face_pose(self.G, R, p + v) for v in self.via_w]
                self.T_stroke = self.T_move * (1.0 + 0.6 * len(via))
                return via + [self._pose(ctx, az, roll, 0.5 * (z_lo + z_hi), self.off_out), self._pose(ctx, az, roll, 0.5 * (z_lo + z_hi), 0.004 - self.d0)]
            return [self._pose(ctx, az, roll, H + self.up_out, self.off_out), self._pose(ctx, az, roll, 0.5 * (z_lo + z_hi), self.off_out),
                    self._pose(ctx, az, roll, 0.5 * (z_lo + z_hi), 0.004 - self.d0)]
        if j == per - 1:                                 # retreat the way it came
            self.T_stroke = self.T_move
            return [self._pose(ctx, az, roll, 0.5 * (z_lo + z_hi), self.off_out), self._pose(ctx, az, roll, H + self.up_out, self.off_out)]
        self.T_stroke = self.T_rub
        off = 0.004 - self.depth
        s = 1.0 if j % 2 else -1.0
        return [self._pose(ctx, az + s * 0.5 * self.daz, roll, z_lo, off), self._pose(ctx, az + s * self.daz, roll, z_hi, off),
                self._pose(ctx, az, roll, 0.5 * (z_lo + z_hi), off), self._pose(ctx, az - s * 0.5 * self.daz, roll, z_hi, off),
                self._pose(ctx, az - s * self.daz, roll, z_lo, off)]

    # ---- run
    def start(self, ctx):
        self.G, self.hand_q = self.G_fn(ctx), dict(self.hand_q_fn(ctx))
        self._pick(ctx)
        self.rows_st, self.n_cov0 = [], (self.cov.count() if self.cov else 0)
        ctx.blackboard[self.key + "_th_rows"] = self.rows_st
        if not self.plan:
            self.i, self.t_start, self.rows, self.Q = 0, ctx.t, [], None
            return
        CG.StrokeLoad.start(self, ctx)

    def step(self, ctx):
        if not self.plan:
            return FH.Status.DONE
        if self.cov is not None:
            p, Rp = self.frame_fn(ctx)
            self.cov.update(ctx, p, Rp)
            ctx.blackboard[self.key + "_th_cov"] = np.flatnonzero(self.cov.done).tolist()
        n_rows = len(self.rows)
        per = self.n_rub + 2
        last = len(self.plan) * per - 1
        i_before = self.i
        if i_before == last:                             # the last retreat: end at its end (StrokeLoad would plan stroke last + 1)
            u = (ctx.t - self.t0) / self.T_stroke
            if u >= 1.0:
                self._row(ctx, i_before)
                ctx.blackboard[self.key + "_strokes_done"] = True
                return FH.Status.DONE
        st = CG.StrokeLoad.step(self, ctx)
        if len(self.rows) > n_rows:
            self._row(ctx, i_before)
        return st

    def _row(self, ctx, i):
        per = self.n_rub + 2
        k, j = divmod(i, per)
        if j == per - 1:
            az, roll = self.plan[k]
            rub = [r for r in self.rows if r["i"] // per == k and 0 < r["i"] % per < per - 1]
            n = self.cov.count() if self.cov else 0
            row = {"station": k, "az": az, "roll": roll, "t": round(ctx.t, 2), "ik_mm": max([r["ik_mm"] for r in rub] or [0.0]),
                   "N_cloth": round(float(np.mean([r["N_cloth"] for r in rub] or [0.0])), 2),
                   "N_hand": round(float(np.mean([r["N_hand"] for r in rub] or [0.0])), 2), "new": n - self.n_cov0, "cov": n}
            self.n_cov0 = n
            self.rows_st.append(row)
            print("TOWELHAND STATION", row, flush=True)
            ctx.mark(skill=self.name, event="station", **row)
