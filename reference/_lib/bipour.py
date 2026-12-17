"""bipour: BIMANUAL POUR = the other hand holds (and tilts) the RECEIVING vessel while one hand pours (2026-12-12).
Opt-in; nothing imports it except plans that ask for it.

Why: a pour into a glass that stands alone on the table leaves the other hand idle on the lap under a leaned trunk
(soda_pour: L hand-thigh 85 N, 7.8 mm self-penetration) and skips the text's "tilt the glass" (M6 0/4).

    rc = BP.Receiver(ctx, "L", "glass", toward=lambda c: -u, tilt_deg=20, lift=0.006)     # in Policy.build
    steps += rc.steps(after="L_press", poured=lambda c: st(c, "R_pour") in ("done", "failed"), pre=[...])
    lip = rc.rim(c) + ...                    # the pourer's outlet goal: the receiver's PLANNED tilted rim centre

The receiver hand: (pre steps, e.g. armclear.lift_off) -> library Reach to a low side wrap (azimuth chosen by whole-arm
posture, armclear.choose) -> WrapGrasp -> Hold (grip regulator, on the hand lane until released) -> Present: the vessel
turned `tilt_deg` toward `toward` about its BASE EDGE on that side and raised `lift` (0 = rocking on the table: the table
carries part of the load), held closed-loop in the world while the trunk and the other arm move -> on `poured`: Carry
back upright -> Place -> Release -> JointHome. No trunk claim (the pourer owns the trunk)."""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.executor import Step
from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import Reach
from hoigenbench.skills.transport import Carry, Place, Present

from . import armclear as AC
from . import pour as PL


def tilt_pose(p0, R0, toward, tilt_deg: float, r_base: float, lift: float = 0.0) -> Pose:
    """The base-frame pose of an upright vessel (p0, R0) after its top is turned tilt_deg toward the horizontal unit
    vector `toward` about the base edge on that side (the edge stays where it was), then raised by `lift`."""
    t = np.asarray(toward, float).copy()
    t[2] = 0.0
    t /= np.linalg.norm(t)
    Rk = PL.rot_about(np.cross([0.0, 0.0, 1.0], t), math.radians(tilt_deg))
    e = np.asarray(p0, float) + r_base * t
    return Pose(e + Rk @ (np.asarray(p0, float) - e) + np.array([0.0, 0.0, float(lift)]), Rk @ np.asarray(R0, float))


def _soft(skill):
    """A Carry that ends not_arrived still hands over (the next step lets go)."""
    from hoigenbench.skills.context import Status as _S
    orig = skill.step
    skill.step = lambda c: (_S.DONE if (r := orig(c)) == _S.FAILED else r)
    return skill


class Receiver:
    def __init__(self, ctx, side: str, obj: str, toward, *, tilt_deg: float = 20.0, lift: float = 0.006, h: float = 0.04,
                 az=(-140.0, -160.0, -120.0, 180.0), mass_kg: float | None = None, rim_z: float | None = None,
                 T_tilt: float = 1.2, T_level: float = 1.2, level_up: float = 0.008, prefix: str | None = None, pre_m: float = 0.0,
                 pre_out: float = 0.07, pre_up: float = 0.02, final: str = "plan", in_gap: float = 0.006, pre_kw: dict | None = None,
                 grasp_kw: dict | None = None, set_down: str = "hand", clearance_m: float = 0.002,
                 reach_kw: dict | None = None, present_kw: dict | None = None, place_kw: dict | None = None,
                 home_kw: dict | None = None, release_kw: dict | None = None, choose_kw: dict | None = None):
        self.side, self.obj, self.toward = side, obj, toward
        self.tilt_deg, self.lift, self.h, self.az = float(tilt_deg), float(lift), float(h), tuple(az)
        self.T_tilt, self.T_level, self.level_up = float(T_tilt), float(T_level), float(level_up)
        self.pre = prefix or f"{side}_g"
        self.pre_m, self.pre_kw = float(pre_m), dict(pre_kw or {})
        self.pre_out, self.pre_up, self.final, self.in_gap, self.grasp_kw = float(pre_out), float(pre_up), final, float(in_gap), dict(grasp_kw or {})
        o = ctx.scene.obj(obj)
        C = ctx.info["constants"]["objects"][obj]
        self.rim_z = float(rim_z if rim_z is not None else C.get("rim_z", o.height))
        self.r_base = float(o.radius_at(0.0))
        self.mass = float(mass_kg if mass_kg is not None else C.get("mass", 0.2))
        self.p0, self.R0 = PL.obj_frame(ctx, obj)                       # the vessel at build time (its spot)
        self.shape = ctx.hands[side].shape("wrap", radius=o.radius_at(self.h), obj=o, thumb="body")
        self.kw = {"reach": dict(reach_kw or {}), "present": dict(present_kw or {}), "place": dict(place_kw or {}),
                   "home": dict(home_kw or {}), "release": dict(release_kw or {}), "choose": dict(choose_kw or {})}
        self.set_down, self.clearance_m = set_down, float(clearance_m)
        self.box: dict = {}

    # ---- geometry -------------------------------------------------------------------------------------------------------
    def _toward(self, c):
        t = self.toward(c) if callable(self.toward) else self.toward
        return np.asarray(t, float)

    def tilted(self, c) -> Pose:
        """The planned presented pose (from the vessel's pose when the grasp closed, else its build-time spot)."""
        p, R = self.box.get("pR", (self.p0, self.R0))
        return tilt_pose(p, R, self._toward(c), self.tilt_deg, self.r_base, self.lift)

    def rim(self, c, measured: bool = False) -> np.ndarray:
        """World rim centre of the presented vessel: planned (default; valid before the hand has moved it) or measured."""
        if measured:
            p, R = PL.obj_frame(c, self.obj)
        else:
            g = self.tilted(c)
            p, R = np.asarray(g.p, float), np.asarray(g.R, float)
        return p + R @ np.array([0.0, 0.0, self.rim_z])

    def presented(self, c) -> bool:
        return bool(c.blackboard.get(f"presented_{self.obj}"))

    def tilt_meas(self, c) -> float:
        _, R = PL.obj_frame(c, self.obj)
        return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))

    # ---- steps ----------------------------------------------------------------------------------------------------------
    def _wrist(self, c, standoff: float = 0.0):
        if "az" not in self.box:
            o = c.scene.obj(self.obj)
            cands = {a: self.shape.wrist_for(o, region=(self.h, a)) for a in self.az}
            if len(cands) > 1:
                best, rows = AC.choose(c, self.side, cands, self.shape.at(0.0), allow=(self.obj,), tag="receiver ",
                                       **self.kw["choose"])
                self.box["az"] = best["key"]
                c.mark(skill="bipour", side=self.side, obj=self.obj, event="wrap_az", az=best["key"], err_mm=round(best["err_mm"], 1),
                       cost=round(best["cost"], 2), stop_margin=best["limit_margin_deg"], stop_joint=best["limit_joint"],
                       flags=best["flags"])
            else:
                self.box["az"] = self.az[0]
        return self.shape.wrist_for(c.scene.obj(self.obj), region=(self.h, self.box["az"]), standoff=standoff)

    def _pre(self, c):
        """The pre-wrap wrist pose: the wrap pose moved pre_out radially OUT of the vessel at the palm's azimuth and pre_up up (the open hand then
        closes in along the palm normal), or (pre_out = 0) backed off pre_m along the shape's own approach direction."""
        if self.pre_out <= 0:
            return self._wrist(c, self.pre_m)
        P = self._wrist(c)
        a = math.radians(self.box["az"])
        return Pose(np.asarray(P.p, float) + self.pre_out * np.array([math.cos(a), math.sin(a), 0.0]) + np.array([0.0, 0.0, self.pre_up]), P.R)

    def _grab_pose(self, c):
        if "pR" not in self.box:
            self.box["pR"] = PL.obj_frame(c, self.obj)
        return self.box["pR"]

    def _tilt_goal(self, c):
        self._grab_pose(c)
        if "W0" not in self.box:                                        # the (commanded) wrist pose with the vessel standing in the hand
            self.box["W0"] = AC.AP.fk(c, self.side, {})
        return self.tilted(c)

    def _hand_back_goal(self, c):
        """The vessel pose that brings the HAND back to where it took the vessel (W0), whatever the vessel has turned in the hand since: goal =
        W0 o (W_now^-1 o O_now). Levelling the vessel itself to upright asks the wrist for the in-hand turn on top of its grasp posture (soda_pour
        dev runs: wrist deviation at its stop, the glass left hanging 30-37 mm above the table)."""
        if "back" not in self.box:
            W0, Wn = self.box["W0"], AC.AP.fk(c, self.side, {})
            p, R = PL.obj_frame(c, self.obj)
            W0R, WnR = np.asarray(W0.R, float), np.asarray(Wn.R, float)
            self.box["back"] = Pose(np.asarray(W0.p, float) + W0R @ (WnR.T @ (np.asarray(p, float) - np.asarray(Wn.p, float))), W0R @ WnR.T @ np.asarray(R, float))
            tl = math.degrees(math.acos(max(-1.0, min(1.0, float(self.box["back"].R[2, 2])))))
            c.mark(skill="bipour", side=self.side, obj=self.obj, event="hand_back", in_hand_tilt_deg=round(tl, 1),
                   dz_mm=round(float(self.box["back"].p[2] - self.p0[2]) * 1e3, 1))
        return self.box["back"]

    def _level_goal(self, c):
        p, R = self._grab_pose(c)
        return Pose(np.asarray(p, float) + np.array([0.0, 0.0, self.level_up]), R)

    def steps(self, *, after=None, when=None, poured, pre=(), home_when=None, final_when=None, lane: str | None = None) -> list:
        """The receiver's Steps. after / when: gate of the first step; pre: Steps run first on this arm (e.g. a
        lift_off from the previous object; the last one's name gates the reach); poured(ctx): the pour is over (the
        pouring vessel is back upright) -> level, place, let go, home. home_when: extra gate of the home. final_when: gate of
        the final approach (a planned joint path assumes a still trunk: wait until the other arm's trunk-moving reach is over)."""
        s, o, n, ln = self.side, self.obj, self.pre, lane or self.side
        st = lambda c, k: c.blackboard.get("steps", {}).get(k)   # noqa: E731
        last = f"{n}place" if self.set_down == "place" else f"{n}level"
        placed = lambda c: st(c, last) in ("done", "failed", "skipped")   # noqa: E731
        out = list(pre)
        first_after = out[-1].name if out else after
        rk = dict({"size": 2 * self.r_base, "obj": o, "trunk": False, "thumb_open_deg": 20, "approach_v_max": 0.12}, **self.kw["reach"])
        if self.pre_m > 0 or self.pre_out > 0:   # the vessel is an OBSTACLE on the way to the pre-wrap pose (dev runs: the library Reach from the other
            # object swept the hand through the glass and knocked it over); only the short final approach may touch it
            out.append(Step(f"{n}pre", AC.reach(s, self._pre, self.shape.at(0.0), allow=(), trunk="fixed",
                                                name=f"{n}pre", **dict({"v_peak": 0.7, "soft_mm": 40.0, "settle_s": 0.05,
                                                                        "plan_kw": {"idle": None}}, **self.pre_kw)),
                            lane=ln, after=first_after, when=(None if out else when)))
            first_after = f"{n}pre"
        # final approach: "plan" = one short planned joint path (the vessel allowed) that stops in_gap short of the contact, the WrapGrasp's palm
        # seek closes it (a dev run: the library Reach at the edge of the arm's range arrived pushing the glass 15-33 mm, index 28 N, middle tip 122 N)
        fin = (AC.reach(s, lambda c: self._wrist(c, self.in_gap), self.shape.at(0.0), allow=(o,), trunk="fixed", name=f"{n}reach",
                        **dict({"v_peak": 0.25, "soft_mm": 25.0, "settle_s": 0.15, "plan_kw": {"idle": None}}, **self.kw["reach"]))
               if self.final == "plan" else Reach(s, goal=self._wrist, shape=self.shape, **rk))
        out += [
            Step(f"{n}reach", fin, lane=ln, after=first_after, when=(final_when if out else when)),
            Step(f"{n}grasp", WrapGrasp(s, o, self.shape, **self.grasp_kw), lane=ln, after=f"{n}reach", overlap_s=0.15),
            Step(f"{n}hold", Hold(s, o, self.shape, mass_kg=self.mass, lose_s=1e6), lane=f"{s}_hand", after=f"{n}grasp", until=placed),
            Step(f"{n}tilt", Present(s, o, goal=self._tilt_goal, T=self.T_tilt, **dict({"free_yaw": False}, **self.kw["present"])),
                 lane=ln, after=f"{n}grasp", until=poured),
        ]
        if self.set_down == "place":     # level the vessel in the air, then the library Place (needs a vessel that has not turned in the hand)
            out += [
                Step(f"{n}level", Carry(s, o, goal=self._level_goal, T=self.T_level, free_yaw=False), lane=ln, after=f"{n}tilt"),
                Step(f"{n}place", Place(s, o, spot_xy=(float(self.p0[0]), float(self.p0[1])), **self.kw["place"]), lane=ln,
                     after=f"{n}level", overlap_s=0.2),
            ]
        else:                            # "hand": the hand goes back to where it took the vessel (lowest point clearance_m over the table), then lets go
            out.append(Step(f"{n}level", _soft(Carry(s, o, goal=self._hand_back_goal, T=self.T_level, free_yaw=False, clearance_m=self.clearance_m)),
                            lane=ln, after=f"{n}tilt"))
        out += [
            Step(f"{n}release", Release(s, o, self.shape, **dict({"back_off": 0.03, "up": 0.04}, **self.kw["release"])), lane=ln,
                 after=last),
            Step(f"{n}home", AC.home(s, gate=f"{n}release", **dict({"T": 1.6}, **self.kw["home"])), lane=ln, after=f"{n}release",
                 overlap_s=0.2, when=home_when),
        ]
        return out
