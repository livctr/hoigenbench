"""Neighbour keep-out modes "free" / "exact", the parked from-above rim pipeline
and the faucet-lever default (handle 2.5) keep every other default. No simulation."""
from types import SimpleNamespace

import numpy as np

from hoigenbench.grasp.families import handle as H
from hoigenbench.grasp.families import power as W
from hoigenbench.grasp.families import precision as P
from tests.test_hx7_library_gaps import _kin


class _Scene:
    names = ["tote", "can", "solo"]

    def obj(self, n):
        b = {"tote": (0.2, 0.1, 0.8), "can": (0.0, 0.3, 0.8), "solo": (0.5, 0.0, 0.8)}[n]
        return SimpleNamespace(base=np.array(b), top=np.array(b) + [0, 0, 0.1], profile=np.array([[0.0, 0.03], [0.1, 0.03]]))


def _kos(mode):
    k = _kin()
    k._body_names = [k.m.body(i).name for i in range(k.m.nbody)]
    k.container_mode = {}
    kos = k.default_keep_outs(_Scene(), "R", objects=True, other_arm=False, body=False, table=False, containers=mode)
    return {ko.name: ko.kind for ko in kos}


def test_neighbour_modes():
    assert _kos(None) == {"tote": "capsule", "can": "capsule", "solo": "capsule"}       # default unchanged
    assert _kos("geom") == {"tote": "geom", "can": "capsule", "solo": "capsule"}       # hollow only
    assert _kos("free") == {"tote": "geom", "can": "geom", "solo": "geom"}             # every free neighbour
    assert _kos("exact") == {"tote": "geom", "can": "geom", "solo": "geom"}


def test_hx10_defaults():
    assert W.TUNE["pipeline"] == "guarded" and "h_from_top" not in P.TUNE and "rim_follow" not in P.TUNE
    assert H.VERSION in ("2.5", "2.6", "2.7", "2.8") and H.TUNE["lever_grasp"] == "auto"
