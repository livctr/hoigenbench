"""Data shipped with hoigenbench (provenance and licences: people/README.md, the repo's NOTICE).

    people/<set>/<version>/<id>/{body.xml, subject.json, identity.npz}   SOMA-X rigid bodies (clinicians/v2)

Generated locally, never shipped (gitignored; SMPL-X's licence forbids redistribution; hoigenbench.sim.smplx_body):

    smplx/SMPLX_<GENDER>.npz                                the user's SMPL-X model files (`hgb smplx install`)
    people/smplx/v1_1/<id>/{body.xml, subject.json}         SMPL-X subjects (GENERATED_SETS), built on first use
    skin/*smplx*                                            their skins, topologies, hand rigs and collider caches

`data_root()` is the one place that decides where the subjects are read from: this folder (vendored and generated
subjects alike).
"""
from __future__ import annotations

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent
GENERATED_SETS = ("smplx",)                          # people/<set>/ built locally (not vendored, not in SHA256SUMS)


def data_root() -> Path:
    """The directory holding ``people/<set>/<version>/<id>/body.xml``."""
    return ASSETS_DIR
