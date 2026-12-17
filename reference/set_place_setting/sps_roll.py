"""set_place_setting reference (2026-11-22), copied with imports renamed to the sps_* copies; defaults: LIFT 0.10 (the plate clears the knife), FG 8 (the plate pivoted in a 5.5 N hold), GX -0.03 / GY 0.145 (centred within 3 cm). Plan-local: a roll of the under-rim hand about its finger axis (deg; negative = from palm-up toward thumb-up for
the right hand), applied to UR.UnderShape.wrist_rel (monkeypatch in this process only; no library edit)."""
import math, numpy as np
from _lib import underrim as UR, finehand as FH
from hoigenbench.skills.kin import Pose
ROLL = [0.0]
_orig = UR.UnderShape.wrist_rel


def wrist_rel(self, rho, h, phi_deg, y=0.0):
    a = math.radians(phi_deg)
    f, n = np.array([math.cos(a), 0.0, math.sin(a)]), np.array([-math.sin(a), 0.0, math.cos(a)])
    r = math.radians(ROLL[0])
    l = np.cross(n, f)                                    # rotate n about f by r (Rodrigues; n is normal to f)
    n = math.cos(r) * n + math.sin(r) * np.cross(f, n)
    R = FH.frame(self.e_f, f, self.e_n, n)
    return Pose(np.array([rho, y, h], float) - R @ self.T0, R)


def enable(roll_deg):
    ROLL[0] = float(roll_deg)
    UR.UnderShape.wrist_rel = wrist_rel
