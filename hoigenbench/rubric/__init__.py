"""Rubrics scored on episode logs (CONTRACT §8).

    from hoigenbench.rubric import Rubric, Item, ItemResult, Event, evaluate, evaluate_run

Shared, task-agnostic modules for the 100 scenarios:
  basics      ramp, runs, contact-episode cleaning, held-for-duration, stationary, onsets, event windows
  signals     quaternions (wxyz), swing-twist, unwrapped relative yaw, forearm twist, tilt, paths, polygons
  anatomy     SOMA-X hand / body maps (palm, phalanges, distal links, MCP knuckles)
  contacts    ContactTable: grouped contact records, c(a, b) episodes, contact points
  grasp       cyl(H, O), tripod(H, O), contact azimuth gaps
  strokes     grip episodes, productive turn strokes, valid releases, reversal totals
  containers  interior tests from interior_profile, fill height from volume
  hygiene     joint limits, penetration, self-penetration, speed caps, LDLJ
"""
from .engine import CATEGORIES, Context, Event, Item, ItemResult, Rubric, evaluate, evaluate_run

__all__ = ["CATEGORIES", "Context", "Event", "Item", "ItemResult", "Rubric", "evaluate", "evaluate_run"]
