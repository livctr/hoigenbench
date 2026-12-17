"""Monitor step: dumps the grip's log rows, the stroke rows and an independent drop check to cg.json every second."""
import json
import numpy as np
from _lib import clothgrip as CG
from hoigenbench.skills.context import Skill, Status


class Mon(Skill):
    name, claims = "mon", ()

    def __init__(self, grip, strokes, key, cloth, side, path, G, timeout_s=1e6):
        self.grip, self.strokes, self.key, self.cloth, self.side, self.path, self.G = grip, strokes, key, cloth, side, path, G
        self.timeout_s, self.next, self.marks, self.ph = timeout_s, 0.0, {}, None

    def start(self, ctx):
        pass

    def step(self, ctx):
        bb = ctx.blackboard
        ph = getattr(self.grip, "phase", None)
        if ph != self.ph:
            self.marks[str(ph)] = round(ctx.t, 2)
            self.ph = ph
        if ctx.t >= self.next:
            self.next = ctx.t + 1.0
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            W = k.wrist(self.side)
            Gw = np.asarray(W.p, float) + np.asarray(W.R, float) @ self.G.g
            V = CG.cloth_verts(ctx, self.cloth)
            d = np.linalg.norm(V - Gw, axis=1)
            end = {"t": round(ctx.t, 2), "n_within_6cm": int((d < 0.06).sum()), "n_within_10cm": int((d < 0.10).sum()), "d_min_mm": round(1e3 * float(d.min()), 1),
                   "cloth_zmin": round(float(V[:, 2].min()), 3), "cloth_zmean": round(float(V[:, 2].mean()), 3), "wrist": np.round(W.p, 3).tolist(),
                   "held": bool(bb.get(self.key + "_held")), "lost": bool(bb.get(self.key + "_lost")), "slip_mm": round(1e3 * float(bb.get(self.key + "_slip", 0.0)), 1)}
            cs = self.marks.get("hold", ctx.t) - self.marks.get("close", ctx.t)
            json.dump({"log": bb.get(self.key + "_log", []), "strokes": bb.get(self.key + "_strokes", []), "marks": self.marks, "end": end,
                       "close_s": round(cs, 2), "T_stroke": getattr(self.strokes, "T_stroke", 1.6),
                       "dropped": bool(self.marks.get("hold") is not None and end["n_within_6cm"] == 0)}, open(self.path() if callable(self.path) else self.path, "w"))
        return Status.RUNNING
