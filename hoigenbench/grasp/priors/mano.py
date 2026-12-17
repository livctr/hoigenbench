"""A minimal numpy MANO layer (joints + mesh) for reading dataset hand poses. It ships NO model data.

The MANO model (Romero, Tzionas & Black 2017, ACM ToG 36(6):245) is licensed for non-commercial research only and may
not be redistributed (mano.is.tue.mpg.de/license.html). This module therefore loads the USER'S OWN copy:

    from hoigenbench.grasp.priors.mano import Mano
    mano = Mano.load()                      # $HGB_MANO_DIR/MANO_RIGHT.npz (or .pkl); see find_model()
    verts, joints = mano.forward(pose48, betas, pca=False, flat_hand_mean=False)   # (778, 3), (16, 3) MANO order

Nothing derived from it (meshes, joint positions of a dataset) may enter the repository: write such files under
results/ (gitignored).

Conventions (match manopth, which DexYCB / TACO / OakInk / HO-3D use):
* pose48 = global axis-angle (3) + 15 joint axis-angles (45) in MANO joint order (index, middle, little, ring,
  thumb; 3 joints each). `pca=True`: the 45 are PCA coefficients (ncomps <= 45) mapped through `hands_components`.
* flat_hand_mean=False adds `hands_mean` to the 45 joint parameters (manopth's default; DexYCB: False).
* No translation is applied; joints[0] is the wrist joint. Datasets with a `trans` add it outside.
SMPL-X's own `hands_meanr` / `hands_componentsr` equal MANO's to 3e-8 (checked on the model files 2026-11-14), so a
PCA hand pose can also be decoded with the SMPL-X model file the project already uses (`Mano.pca_basis_from_smplx`).
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DIRS = ("~/Datasets/research_only/mano",)     # a local default location (not part of the repo)


def find_model(side: str = "right", root: str | os.PathLike | None = None) -> Path:
    """The user's MANO_{RIGHT,LEFT}.npz / .pkl: `root`, else $HGB_MANO_DIR, else DEFAULT_DIRS. Raises FileNotFoundError
    with what to do (download from mano.is.tue.mpg.de after accepting its licence)."""
    name = f"MANO_{side.upper()}"
    dirs = [root] if root else ([os.environ["HGB_MANO_DIR"]] if os.environ.get("HGB_MANO_DIR") else []) + list(DEFAULT_DIRS)
    for d in dirs:
        d = Path(d).expanduser()
        for ext in (".npz", ".pkl"):
            for p in (d / f"{name}{ext}", d / "models" / f"{name}{ext}", d / "mano_v1_2" / "models" / f"{name}{ext}"):
                if p.exists():
                    return p
    raise FileNotFoundError(f"{name}: not found in {dirs}. Download MANO from https://mano.is.tue.mpg.de (account and "
                            "licence acceptance required) and set HGB_MANO_DIR.")


def _rodrigues(aa: np.ndarray) -> np.ndarray:
    """(N, 3) axis-angle -> (N, 3, 3)."""
    aa = np.asarray(aa, float).reshape(-1, 3)
    th = np.linalg.norm(aa, axis=1, keepdims=True)
    k = aa / np.maximum(th, 1e-12)
    K = np.zeros((len(aa), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, :, None], np.cos(th)[:, :, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


@dataclass
class Mano:
    v_template: np.ndarray        # (778, 3)
    shapedirs: np.ndarray         # (778, 3, 10)
    posedirs: np.ndarray          # (778, 3, 135)
    J_regressor: np.ndarray       # (16, 778)
    weights: np.ndarray           # (778, 16)
    parents: np.ndarray           # (16,)
    hands_components: np.ndarray  # (45, 45)
    hands_mean: np.ndarray        # (45,)
    faces: np.ndarray
    side: str = "right"

    @classmethod
    def load(cls, side: str = "right", path: str | os.PathLike | None = None) -> "Mano":
        p = Path(path) if path else find_model(side)
        if p.suffix == ".npz":
            d = dict(np.load(p, allow_pickle=True))
        else:
            with open(p, "rb") as fh:
                d = pickle.load(fh, encoding="latin1")       # the official .pkl needs chumpy installed
        J = d["J_regressor"]
        J = J.toarray() if hasattr(J, "toarray") else np.asarray(J)
        kt = np.asarray(d["kintree_table"])
        parents = kt[0].astype(int)
        parents[0] = -1
        return cls(np.asarray(d["v_template"], float), np.asarray(d["shapedirs"], float),
                   np.asarray(d["posedirs"], float), J.astype(float), np.asarray(d["weights"], float), parents,
                   np.asarray(d["hands_components"], float), np.asarray(d["hands_mean"], float),
                   np.asarray(d["f"]).astype(int), side)

    @staticmethod
    def pca_basis_from_smplx(npz: str | os.PathLike, side: str = "right") -> tuple[np.ndarray, np.ndarray]:
        """(hands_components, hands_mean) from an SMPL-X model file (same values as MANO's)."""
        d = np.load(npz, allow_pickle=True)
        s = "r" if side.startswith("r") else "l"
        return np.asarray(d[f"hands_components{s}"], float), np.asarray(d[f"hands_mean{s}"], float)

    def full_pose(self, pose: np.ndarray, pca: bool = False, flat_hand_mean: bool = False) -> np.ndarray:
        """(48,) global + 45 joint axis-angles from a dataset pose vector (axis-angle or PCA coefficients)."""
        pose = np.asarray(pose, float).ravel()
        glob, rest = pose[:3], pose[3:]
        if pca:
            rest = rest @ self.hands_components[: len(rest)]
        if not flat_hand_mean:
            rest = rest + self.hands_mean
        return np.concatenate([glob, rest])

    def forward(self, pose: np.ndarray, betas: np.ndarray | None = None, pca: bool = False,
                flat_hand_mean: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(verts (778, 3), joints (16, 3)) in MANO's frame, no translation."""
        full = self.full_pose(pose, pca, flat_hand_mean)
        b = np.zeros(10) if betas is None else np.asarray(betas, float).ravel()[:10]
        v_shaped = self.v_template + self.shapedirs[:, :, : len(b)] @ b
        J = self.J_regressor @ v_shaped
        R = _rodrigues(full)                                         # (16, 3, 3)
        pose_feat = (R[1:] - np.eye(3)[None]).reshape(-1)
        v_posed = v_shaped + self.posedirs @ pose_feat
        G = np.zeros((16, 4, 4))
        for i in range(16):
            T = np.eye(4)
            T[:3, :3] = R[i]
            T[:3, 3] = J[i] - (J[self.parents[i]] if i else 0.0)
            G[i] = T if i == 0 else G[self.parents[i]] @ T
        joints = G[:, :3, 3].copy()
        Gr = G.copy()
        Gr[:, :3, 3] -= np.einsum("nij,nj->ni", G[:, :3, :3], J)          # remove the rest joint positions
        Tv = np.einsum("vk,kij->vij", self.weights, Gr)
        verts = np.einsum("vij,vj->vi", Tv[:, :3, :3], v_posed) + Tv[:, :3, 3]
        return verts, joints

    def segment_of_vertex(self) -> np.ndarray:
        """(778,) the MANO joint (0..15) with the largest skinning weight per vertex (0 = palm)."""
        return np.argmax(self.weights, axis=1)
