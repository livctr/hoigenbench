"""The 21-keypoint hand layout shared by the datasets and this body's hand v3 (no dataset values in this file).

Canonical order (DexYCB's / OpenPose's; MANO's 16 joints + 5 fingertips reordered):

    0 wrist
    1 thumb1 (MANO's thumb CMC joint)  2 thumb2 (MCP)  3 thumb3 (IP)  4 thumb tip
    5 index1 (MCP)   6 index2 (PIP)   7 index3 (DIP)   8 index tip
    9 middle1 ..    12 middle tip
   13 ring1 ..      16 ring tip
   17 little1 ..    20 little tip

MANO's own joint order is wrist, index1-3, middle1-3, little1-3, ring1-3, thumb1-3 (Romero et al. 2017, SIGGRAPH Asia,
"Embodied Hands"; the same order as SMPL-X's hand joints); fingertips are not MANO joints and are taken from mesh
vertices (MANO_TIP_VERTS, the convention of the manopth / DexYCB toolkits).

On this body (hand v3, hoigenbench.sim.hand): the wrist is the `{S}Hand` body origin; thumb2 / thumb3 are the
`{S}HandThumb2` / `Thumb3` origins; finger MCP / PIP / DIP are the `{S}Hand{F}2..4` origins; tips are the
`{S}Hand{F}End` sites. The thumb CMC is NOT at MANO's thumb1: GEOMETRY_VERSION 6 moved this body's CMC pivot 12.3 mm
proximally along the metacarpal to the trapezium, while
SMPL-X / MANO's thumb1 sits mid-metacarpal. `ours()` therefore places keypoint 1 on our metacarpal at the old
SMPL-X position (THUMB1_OFFSET_M distal of our Thumb1 origin, along the metacarpal) and the retargeter weights it low.
"""
from __future__ import annotations

import numpy as np

NAMES = ("wrist",
         "thumb1", "thumb2", "thumb3", "thumb_tip",
         "index1", "index2", "index3", "index_tip",
         "middle1", "middle2", "middle3", "middle_tip",
         "ring1", "ring2", "ring3", "ring_tip",
         "little1", "little2", "little3", "little_tip")
FINGERS = ("thumb", "index", "middle", "ring", "little")
TIPS = (4, 8, 12, 16, 20)
PALM = (0, 5, 9, 13, 17)            # wrist + the four MCPs: the (nearly) rigid palm used for the similarity alignment
# MANO joint index (0..15) -> canonical index; tips come from vertices
MANO_TO_CANON = {0: 0, 13: 1, 14: 2, 15: 3, 1: 5, 2: 6, 3: 7, 4: 9, 5: 10, 6: 11, 10: 13, 11: 14, 12: 15,
                 7: 17, 8: 18, 9: 19}
# fingertip vertices of the MANO mesh (thumb, index, middle, ring, little): the manopth / DexYCB-toolkit convention
MANO_TIP_VERTS = (745, 317, 444, 556, 673)
# canonical keypoint -> this body's hand: ("body", name suffix) or ("site", suffix); "{S}" = Right / Left
OURS = {0: ("body", ""), 1: ("thumb1", "Thumb1"), 2: ("body", "Thumb2"), 3: ("body", "Thumb3"),
        4: ("site", "ThumbEnd")}
for _f, _soma in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Pinky")):
    _b = NAMES.index(f"{_f}1")
    OURS[_b] = ("body", f"{_soma}2")
    OURS[_b + 1] = ("body", f"{_soma}3")
    OURS[_b + 2] = ("body", f"{_soma}4")
    OURS[_b + 3] = ("site", f"{_soma}End")
THUMB1_OFFSET_M = 0.0123             # GEOMETRY_VERSION 6's CMC move (smplx_body.THUMB_CMC_FRACTION)


def from_mano(joints16: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """(21, 3) canonical keypoints from MANO joints (16, 3, MANO order) and its mesh vertices (778, 3)."""
    out = np.zeros((21, 3))
    for m, c in MANO_TO_CANON.items():
        out[c] = joints16[m]
    for c, v in zip(TIPS, MANO_TIP_VERTS):
        out[c] = verts[v]
    return out


def mirror_x(kp: np.ndarray) -> np.ndarray:
    """A left hand as the mirror image of a right one (x -> -x), the convention of this body's hands."""
    k = np.array(kp, float, copy=True)
    k[..., 0] *= -1.0
    return k


def aperture(kp: np.ndarray) -> np.ndarray:
    """Thumb-tip to index-tip distance (m), per frame for (T, 21, 3) or a scalar for (21, 3)."""
    k = np.asarray(kp, float)
    return np.linalg.norm(k[..., 4, :] - k[..., 8, :], axis=-1)
