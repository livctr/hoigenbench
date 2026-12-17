"""SMPL-X subjects: the stock SMPL-X v1.1 model (betas 0 by default) as a hoigenbench body, generated locally.

    from hoigenbench.sim.body import load_body
    b = load_body({"set": "smplx", "version": "v1_1", "id": "neutral"}, hand="v2", pads="on")   # builds on demand

    hgb smplx install ~/Downloads/models_smplx_v1_1.zip      # copies SMPLX_{NEUTRAL,MALE,FEMALE}.npz, checks them
    hgb smplx build [--id neutral]                           # (re)generates the subject's files

SMPL-X (Pavlakos et al., CVPR 2019; https://smpl-x.is.tue.mpg.de) may not be redistributed, so nothing derived from
it is committed: the user installs the model files, and the body, skin, topology and hand rig are generated into
gitignored places (see the repository's .gitignore and NOTICE):

    hoigenbench/assets/smplx/SMPLX_<GENDER>.npz                    the user's model files ($HGB_SMPLX_DIR overrides)
    hoigenbench/assets/people/smplx/v1_1/<id>/{body.xml, subject.json}
    hoigenbench/assets/skin/smplx_v1_1_<id>.npz                    skin for colliders.py (format: colliders._skin)
    hoigenbench/assets/skin/smplx_v1_1_<id>_topology.npz           faces, weights, ownership (colliders.topology)
    hoigenbench/assets/skin/smplx_v1_1_<id>_hand_rig_right.npz     the v2 hand's rig (format: hand_data/soma_hand_rig_right)
    (+ capsule / hull-template caches derived from them, all with "smplx" in their names)

Ids: "neutral", "male", "female" = the gendered models at betas 0 (a healthy adult; no impairment, no population
fit). Every output records a geometry key (model npz sha1, gender, betas, GEOMETRY_VERSION); `ensure` rebuilds what
is missing or stale (a few seconds), and only body.xml / subject.json when just GENERATOR_VERSION moved (masses: the
capsule fits derived from the skin stay valid). Without the model files, already generated outputs of this
GENERATOR_VERSION are used as they are (e.g. in the model-under-test's workspace, which never gets the model files).

The SMPL-X math is our own (numpy; the `smplx` package's code is under MPI's non-commercial licence and is not used):
v_shaped = v_template + shapedirs[..., :n] betas; J = J_regressor v_shaped; linear blend skinning with SMPL-X's pose
blend shapes (posedirs . (R_j - I) over the 54 non-root joints), the joint frames aligned with the world at the zero
pose (SMPL-X's T-pose: arms out, hands flat).

Native frame (as SOMA's body.xml): z up, the subject faces -y, left = +x, the pelvis joint at x = y = 0, the lowest
skin on z = 0; qpos0 = SMPL-X straightened into SOMA's T-pose (`straighten`: arms, hands and fingers along +-x, palms
down, legs vertical, feet as SMPL-X has them; SMPL-X's own zero pose is kinked) with every link frame world-aligned.
SMPL-X is y up and faces +z with the left at +x: a turn of +90 deg about x (TO_NATIVE).

Links: SOMA's rig names (a generic convention; CONTRACT section 3), mapped from SMPL-X's joints by LINK below:
pelvis -> Hips, spine1/2/3 -> Spine1/Spine2/Chest, neck -> Neck1, head (+ jaw, eyes) -> Head, collar -> Shoulder,
shoulder -> Arm, elbow -> ForeArm, wrist -> Hand, thumb1/2/3 -> Thumb1/2/3, index1/2/3 -> Index2/3/4 (same for middle,
ring, pinky: SMPL-X has no metacarpal joints), hip -> Leg, knee -> Shin, ankle -> Foot, foot -> ToeBase. Neck2 is an
extra link midway between SMPL-X's neck and head joints; the neck skin beyond the plane through it (normal along the
neck) is Neck2's. Each skin vertex belongs to its dominant joint's link; the two eyeballs (separate closed shells
inside the head) are not skin.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import shutil
import zipfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..assets import ASSETS_DIR

SET, VERSION = "smplx", "v1_1"
GENDERS = {"neutral": "NEUTRAL", "male": "MALE", "female": "FEMALE"}
SEX = {"neutral": None, "male": "male", "female": "female"}     # subject.json targets.sex (None = both sexes)
MODEL_ENV = "HGB_SMPLX_DIR"
MODEL_DIR = ASSETS_DIR / "smplx"
PEOPLE_DIR = ASSETS_DIR / "people" / SET
SKIN_DIR = ASSETS_DIR / "skin"
DOWNLOAD_URL = "https://smpl-x.is.tue.mpg.de"
# Two versions (generator 5 split them, so that a change of masses does not refit any collider):
# GEOMETRY_VERSION: bump when the geometry changes (skin, topology, hand rig, body.xml's frames / joints / geoms):
#   every output is rebuilt and the caches derived from the old ones (capsule fits, hull templates) are dropped. It is
#   the `generator_version` inside the geometry key every output carries (model_key), so files of an older generator
#   whose geometry is unchanged keep their key.
# GENERATOR_VERSION: bump for anything else in body.xml / subject.json (masses, inertia, recorded fields): ensure()
#   rewrites body.xml and subject.json only (build_body; it checks that body.xml's geometry came out unchanged).
GEOMETRY_VERSION = 6                 # 2: straightened T-pose, de Leva hip planes; 3: symmetric joints, legs 4 deg;
                                     # 4: arms-down angles from the 0.41 m seated start; 6: thumb CMC pivot at the
                                     # trapezium (THUMB_CMC_FRACTION), not SMPL-X's mid-metacarpal thumb1 (5: the
                                     # same with the wrong root of _thumb_cmc, live for minutes on 2026-11-13)
GENERATOR_VERSION = 6                # 5: regional segment densities, BMI-consistent total mass, mirror-symmetric mass
                                     # ownership (mass only); 6: mirror-symmetric interior cells (mass only)
N_BETAS = 10                        # betas recorded (all 0 for the stock ids); SMPL-X v1.1 has 300 (+ 100 expression)
AGE = 30.0                          # subject.json targets.age: a healthy young adult (joint_limits.subject_profile)
# ---- mass (generator 5) -------------------------------------------------------------------------------------------
# Segment densities (kg/m^3) of Dempster 1955 (WADC TR 55-159; 8 male cadavers), as tabulated by Winter, Biomechanics
# and Motor Control of Human Movement (4th ed., 2009), table 4.1: the distal segments are denser (more bone, less fat),
# the thorax light (the lungs). They set the *distribution* of mass over the links (DENSITY_REGION); the total is set by
# whole_body_mass (Dempster's lean elderly cadavers give a whole-body 1.03 g/cm^3 on this skin, i.e. 78.4 kg, BMI 26.3:
# denser than a living adult with air in the lungs), and every region's density is scaled by the same factor.
DEMPSTER_DENSITY = {"hand": 1160.0, "forearm": 1130.0, "upper_arm": 1070.0, "shoulder": 1040.0, "thorax": 920.0,
                    "abdomen_pelvis": 1010.0, "head_neck": 1110.0, "thigh": 1050.0, "shank": 1090.0, "foot": 1100.0}
# Dempster's trunk boundaries: thorax C7/T1 - T12/L1 (the diaphragm), abdomen T12/L1 - L4/L5, pelvis below. SMPL-X's
# spine2 joint sits at 0.69 x stature (T12/L1 ~0.65-0.70): Spine2 and Chest are thorax, Spine1 and Hips abdomen +
# pelvis; the clavicle links are Dempster's "shoulder".
DENSITY_REGION = {"Hips": "abdomen_pelvis", "Spine1": "abdomen_pelvis", "Spine2": "thorax", "Chest": "thorax",
                  "Neck1": "head_neck", "Neck2": "head_neck", "Head": "head_neck", "Shoulder": "shoulder",
                  "Arm": "upper_arm", "ForeArm": "forearm", "Hand": "hand", "Leg": "thigh", "Shin": "shank",
                  "Foot": "foot", "ToeBase": "foot"}
# Whole-body mass (whole_body_mass): tissue density from body fat consistent with the body's own BMI, plus the lungs'
# air at functional residual capacity (the skin encloses the lungs).
SIRI_FAT, SIRI_FFM = 900.0, 1100.0  # Siri 1961 two-compartment densities (kg/m^3): %fat = 495 / D - 450 (D in g/cm^3)
DEURENBERG = (1.20, 0.23, -10.8, -5.4)   # Deurenberg, Weststrate & Seidell, Br J Nutr 65:105 (1991): %fat = 1.20 BMI
                                         # + 0.23 age - 10.8 sex - 5.4 (sex 1 = male, 0 = female)
FRC_ECCS = {"male": (2.34, 0.009, -1.09), "female": (2.24, 0.001, -1.00)}   # Quanjer et al., Eur Respir J 6 Suppl
                                         # 16:5 (1993; ECCS): FRC (l) = a H(m) + b age + c


def _region(link: str) -> str:
    st = link.removeprefix("Left").removeprefix("Right")
    return DENSITY_REGION["Hand" if st.startswith("Hand") else st]


def whole_body_mass(volume_m3: float, stature_m: float, sex: str | None, age: float) -> dict:
    """The body's mass from its closed-skin volume: (volume - lung air at FRC) x tissue density, the tissue density
    from the body fat that the resulting BMI predicts (Deurenberg 1991 -> Siri 1961), iterated to a fixed point. sex
    None (both sexes): the mean of the men's and women's FRC and tissue densities."""
    sexes = ("male", "female") if sex is None else (sex,)
    frc = float(np.mean([FRC_ECCS[s][0] * stature_m + FRC_ECCS[s][1] * age + FRC_ECCS[s][2] for s in sexes])) / 1000
    a, b, c, d = DEURENBERG
    rho, mass = 1040.0, 0.0
    for _ in range(50):
        mass = rho * (volume_m3 - frc)
        bmi = mass / stature_m ** 2
        fat = {s: (a * bmi + b * age + c * (s == "male") + d) / 100 for s in sexes}
        rho_new = float(np.mean([1.0 / (f / SIRI_FAT + (1 - f) / SIRI_FFM) for f in fat.values()]))
        if abs(rho_new - rho) < 1e-9:
            break
        rho = rho_new
    mass = rho * (volume_m3 - frc)
    return {"mass_kg": mass, "bmi": mass / stature_m ** 2, "fat_pct": {s: round(100 * f, 3) for s, f in fat.items()},
            "tissue_density_kg_m3": rho, "frc_l": 1000 * frc, "mean_density_kg_m3": mass / volume_m3,
            "volume_m3": volume_m3}
TO_NATIVE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # SMPL-X frame -> native: +90 deg about x

# SMPL-X's 55 joints (kintree order; smplx v1.1 npz)
_FINGERS = ("index", "middle", "pinky", "ring", "thumb")
JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
    "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw", "left_eye_smplhf",
    "right_eye_smplhf",
    *(f"left_{f}{k}" for f in _FINGERS for k in (1, 2, 3)),
    *(f"right_{f}{k}" for f in _FINGERS for k in (1, 2, 3)),
)
_BODY_LINK = {
    "pelvis": "Hips", "spine1": "Spine1", "spine2": "Spine2", "spine3": "Chest", "neck": "Neck1", "head": "Head",
    "jaw": "Jaw", "left_eye_smplhf": "LeftEye", "right_eye_smplhf": "RightEye",
}
_LIMB_LINK = {"collar": "Shoulder", "shoulder": "Arm", "elbow": "ForeArm", "wrist": "Hand", "hip": "Leg",
              "knee": "Shin", "ankle": "Foot", "foot": "ToeBase"}


def _link_name(j: str) -> str:
    if j in _BODY_LINK:
        return _BODY_LINK[j]
    side, rest = j.split("_", 1)
    S = side.capitalize()
    if rest in _LIMB_LINK:
        return S + _LIMB_LINK[rest]
    f, k = rest[:-1], int(rest[-1])
    return f"{S}Hand{f.capitalize()}{k if f == 'thumb' else k + 1}"


# SMPL-X joint -> topology joint name (= the MuJoCo link, except Jaw / LeftEye / RightEye, which colliders.link_of
# maps to Head).
LINK = {j: _link_name(j) for j in JOINT_NAMES}
# topology joints after SMPL-X's 55: the extra neck link and the end points colliders.py's bone axes may use
EXTRA = ("Neck2", "HeadEnd", "LeftToeEnd", "RightToeEnd")
TOPO_NAMES = tuple(LINK[j] for j in JOINT_NAMES) + EXTRA
EYES = ("left_eye_smplhf", "right_eye_smplhf")


# =================================================================================================================
# model files
# =================================================================================================================
def model_dir() -> Path:
    v = os.environ.get(MODEL_ENV)
    return Path(v) if v else MODEL_DIR


def model_file(gender: str) -> Path:
    return model_dir() / f"SMPLX_{GENDERS[gender]}.npz"


def _missing_msg(gender: str) -> str:
    return (f"SMPL-X model file {model_file(gender)} is missing. SMPL-X may not be redistributed: register and "
            f"download SMPL-X v1.1 (NPZ) from {DOWNLOAD_URL}, then run `hgb smplx install <zip-or-dir>` (or set "
            f"${MODEL_ENV} to a folder holding SMPLX_{GENDERS[gender]}.npz).")


REQUIRED = {"v_template": 2, "shapedirs": 3, "posedirs": 3, "J_regressor": 2, "weights": 2, "kintree_table": 2,
            "f": 2}


def _check_arrays(z, name: str) -> dict:
    out = {}
    for k, nd in REQUIRED.items():
        if k not in z.files:
            raise ValueError(f"{name}: not an SMPL-X model file (no {k!r})")
        a = np.asarray(z[k])
        if a.ndim != nd:
            raise ValueError(f"{name}: {k} has shape {a.shape}")
        out[k] = a
    V = len(out["v_template"])
    if (out["shapedirs"].shape[:2] != (V, 3) or out["posedirs"].shape[:2] != (V, 3)
            or out["posedirs"].shape[2] != 9 * (len(JOINT_NAMES) - 1) or out["weights"].shape != (V, len(JOINT_NAMES))
            or out["J_regressor"].shape != (len(JOINT_NAMES), V) or out["kintree_table"].shape != (2, len(JOINT_NAMES))):
        raise ValueError(f"{name}: unexpected array shapes for SMPL-X (55 joints): "
                         f"{ {k: v.shape for k, v in out.items()} }")
    return out


@lru_cache(maxsize=None)
def _sha1(path: str, size: int, mtime: float) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha1(path: Path) -> str:
    st = path.stat()
    return _sha1(str(path), st.st_size, st.st_mtime)


@lru_cache(maxsize=3)
def load_model(gender: str) -> dict:
    """The gender's SMPL-X arrays (float64): v_template (V,3), shapedirs (V,3,B), posedirs (V,3,486), J_regressor
    (55,V), weights (V,55), parents (55,), f (F,3); and its sha1. SMPL-X's frame (y up, facing +z, left +x)."""
    path = model_file(gender)
    if not path.exists():
        raise FileNotFoundError(_missing_msg(gender))
    with np.load(path, allow_pickle=False) as z:
        a = _check_arrays(z, str(path))
    parents = a["kintree_table"][0].astype(np.int64)
    parents[0] = -1
    m = {"v_template": a["v_template"].astype(float), "shapedirs": a["shapedirs"].astype(float),
         "posedirs": a["posedirs"].astype(float), "J_regressor": a["J_regressor"].astype(float),
         "weights": a["weights"].astype(float), "parents": parents, "f": a["f"].astype(np.int64),
         "sha1": file_sha1(path), "file": path.name, "gender": gender}
    J = m["J_regressor"] @ m["v_template"]
    jn = {n: J[i] for i, n in enumerate(JOINT_NAMES)}
    if not (jn["left_hip"][0] > 0 > jn["right_hip"][0] and jn["head"][1] > jn["pelvis"][1]
            and jn["left_eye_smplhf"][2] > jn["head"][2]):
        raise ValueError(f"{path} is not in SMPL-X's frame (y up, facing +z, the left at +x)")
    return m


def install(src: str | Path, dest: Path | None = None) -> list[Path]:
    """Copy SMPLX_{NEUTRAL,MALE,FEMALE}.npz from SMPL-X's download (the zip, or a folder holding them, e.g. the
    unpacked models/smplx/) into hoigenbench/assets/smplx/ (or `dest`), and check that each loads. Only those files
    are read, as data (np.load without pickles); nothing in the archive is executed or unpacked elsewhere."""
    src = Path(src).expanduser()
    dest = Path(dest) if dest else MODEL_DIR
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    wanted = {f"SMPLX_{g}.npz" for g in GENDERS.values()}
    if src.is_file() and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as zf:
            members = {Path(n).name: n for n in zf.namelist() if Path(n).name in wanted}
            for name in sorted(members):
                data = zf.read(members[name])
                with np.load(io.BytesIO(data), allow_pickle=False) as z:
                    _check_arrays(z, f"{src}:{members[name]}")
                tmp = dest / f".{name}.{os.getpid()}.tmp"
                tmp.write_bytes(data)
                os.replace(tmp, dest / name)
                out.append(dest / name)
    elif src.is_dir():
        found = {p.name: p for p in src.rglob("SMPLX_*.npz") if p.name in wanted}
        for name in sorted(found):
            with np.load(found[name], allow_pickle=False) as z:
                _check_arrays(z, str(found[name]))
            if found[name].resolve() != (dest / name).resolve():
                shutil.copyfile(found[name], dest / f".{name}.tmp")
                os.replace(dest / f".{name}.tmp", dest / name)
            out.append(dest / name)
    else:
        raise FileNotFoundError(f"{src}: not a zip file or a folder")
    if not out:
        raise FileNotFoundError(f"{src}: no SMPLX_NEUTRAL/MALE/FEMALE.npz inside (SMPL-X v1.1, NPZ format, from "
                                f"{DOWNLOAD_URL})")
    load_model.cache_clear()
    for p in out:
        load_model(next(g for g, G in GENDERS.items() if p.name == f"SMPLX_{G}.npz"))
    return out


# =================================================================================================================
# SMPL-X math (numpy)
# =================================================================================================================
def betas_vector(betas=None, n: int = N_BETAS) -> np.ndarray:
    b = np.zeros(n) if betas is None else np.asarray(betas, float).ravel()
    return b


MIRROR = np.diag([-1.0, 1.0, 1.0])  # the sagittal mirror x -> -x (SMPL-X's frame and the native frame alike)
_MIDLINE = ("pelvis", "spine1", "spine2", "spine3", "neck", "head", "jaw")


def symmetrize_joints(J: np.ndarray) -> np.ndarray:
    """Mirror-averaged joints (55,3): a left / right pair becomes J_L' = (J_L + M J_R) / 2, J_R' = M J_L'; midline
    joints get x = 0. SMPL-X's template mesh is mirror-symmetric (mirrored nearest-vertex distance: median 0.004 mm,
    max 0.013 mm) but its J_regressor is not (neutral: the left elbow 30.8 mm off its mirror in y, the ankles 16 mm, the
    knees 12 mm, the hips 11 mm): for a reference "normal" body the joints are made symmetric."""
    out = np.array(J, float).copy()
    for i, n in enumerate(JOINT_NAMES):
        if n.startswith("left_"):
            r = JOINT_NAMES.index("right_" + n[5:])
            out[i] = 0.5 * (J[i] + MIRROR @ J[r])
            out[r] = MIRROR @ out[i]
        elif n in _MIDLINE:
            out[i, 0] = 0.0
    return out


def shaped(m: dict, betas=None, symmetric: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(v_shaped (V,3), J (55,3)) at the zero pose, SMPL-X's frame; symmetric: the joints mirror-averaged
    (symmetrize_joints, after shaping)."""
    b = betas_vector(betas)
    nb = min(len(b), m["shapedirs"].shape[2])
    v = m["v_template"] + m["shapedirs"][:, :, :nb] @ b[:nb]
    J = m["J_regressor"] @ v
    return v, (symmetrize_joints(J) if symmetric else J)


def lbs(m: dict, betas=None, local: np.ndarray | None = None, pose_blend: bool = True,
        blend_scale: np.ndarray | None = None, blend_ref: np.ndarray | None = None, symmetric: bool = False
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SMPL-X's skinning: (verts (V,3), joints (55,3), world rotations (55,3,3)), SMPL-X's frame, unposed root at the
    origin as SMPL-X has it. local: (55,3,3) joint rotations relative to the parent (frames world-aligned at the zero
    pose), None = the zero pose. pose_blend: add the pose blend shapes (posedirs . vec(R_j - I), j = 1..54);
    blend_scale (V,): per-vertex factor on them, or on their change from those of the rotations `blend_ref` (55,3,3).
    symmetric: rotate about the mirror-averaged joints (symmetrize_joints)."""
    v, J = shaped(m, betas, symmetric)
    n = len(JOINT_NAMES)
    R = np.tile(np.eye(3), (n, 1, 1)) if local is None else np.asarray(local, float)
    vp = v
    if pose_blend and local is not None:
        off = m["posedirs"] @ (R[1:] - np.eye(3)).reshape(-1)       # (V,3)
        if blend_scale is not None:
            base = 0.0 if blend_ref is None else m["posedirs"] @ (np.asarray(blend_ref)[1:] - np.eye(3)).reshape(-1)
            off = base + blend_scale[:, None] * (off - base)
        vp = v + off
    par = m["parents"]
    Rw = np.empty_like(R)
    tw = np.empty((n, 3))
    for j in range(n):
        if par[j] < 0:
            Rw[j], tw[j] = R[j], J[j]
        else:
            Rw[j] = Rw[par[j]] @ R[j]
            tw[j] = Rw[par[j]] @ (J[j] - J[par[j]]) + tw[par[j]]
    A_t = tw - np.einsum("jab,jb->ja", Rw, J)                    # skinning transforms (Rw, A_t)
    W = m["weights"]
    Rv = np.einsum("vj,jab->vab", W, Rw)
    tv = W @ A_t
    verts = np.einsum("vab,vb->va", Rv, vp) + tv
    return verts, tw, Rw


def to_native(X: np.ndarray) -> np.ndarray:
    return np.asarray(X, float) @ TO_NATIVE.T


def local_from_native(R_native: np.ndarray) -> np.ndarray:
    """A joint rotation given in the native frame, as SMPL-X takes it (its own frame)."""
    return TO_NATIVE.T @ R_native @ TO_NATIVE


def joint_index(name: str) -> int:
    return JOINT_NAMES.index(name)


def _rot_onto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest rotation taking unit vector a onto unit vector b."""
    from scipy.spatial.transform import Rotation
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(v / s * np.arctan2(s, float(a @ b))).as_matrix()


_STRAIGHT_FINGERS = ("index", "middle", "ring", "pinky")
# Each straightened leg's (hip -> ankle) angle from vertical, laterally (deg; generator 3, decided 2026-11-13). SMPL-X's
# hip joints are 12.1 cm apart (c000's 21.5), so vertical legs (generator 2) brought the thighs' skins within 0.7 mm and
# the shins' within 7.9 mm of each other, and the capsule fitter, kept out of the other leg's skin, fitted the shins
# 0.55 / 0.58 and the seated thighs 0.35 / 0.33 within 3 mm; at 4 deg (ankles 23 cm apart) 0.71 / 0.83 and 0.63 / 0.67.
# The joint angles stay anatomical: subject.json rest_pose.joint_refs gives body.py the hinge values of this rest pose
# (JOINT_REFS: hip abduction +4, and ankle inversion +4, the flat foot under the tilted shank).
LEG_ABDUCTION_DEG = 4.0
JOINT_REFS = {"hip_abd": LEG_ABDUCTION_DEG, "ankle_inv": LEG_ABDUCTION_DEG} if LEG_ABDUCTION_DEG else {}


def straighten(m: dict, betas=None, symmetric: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """The straight, symmetric T-pose the generated body takes as its rest pose (qpos0), as joint rotations from
    SMPL-X's zero pose (about the mirror-averaged joints, symmetric=True), whose template is kinked (elbows 6.9 / 22.7 deg R / L, knees 9.1 / 14.7, humerus 7.6 / 15.6
    deg below horizontal, thighs 7-8 deg abducted: neutral model) while body.py's hinge references and joint_limits v3
    assume SOMA's straight T-pose. Per bone, in kinematic order, the shortest rotation (no twist) that lays it on its
    target, given its parents' rotations:
      * humerus (shoulder -> elbow), forearm (elbow -> wrist), hand (wrist -> middle MCP), each finger's proximal and
        middle phalanx (joint -> next joint) and distal phalanx (DIP -> the centroid of its skin): along +-x (lateral);
        the hand then twisted about its axis until the palm's normal (wrist / index MCP / little MCP plane) is -z;
      * thigh (hip -> knee), shank (knee -> ankle): -z turned LEG_ABDUCTION_DEG (4 deg) laterally; the foot keeps
        SMPL-X's orientation (world rotation identity: sole flat, toes along -y);
      * every other joint (spine, neck, head, clavicles, thumb, toes) as SMPL-X has it (relative to its parent).
    Native frame. Returns (local (55,3,3), world (55,3,3), info: per joint rotation vector and angle (deg), wrist twist
    (deg))."""
    from scipy.spatial.transform import Rotation
    v, J = shaped(m, betas, symmetric)
    Jn = to_native(J)
    Vn = to_native(v)
    dom = m["weights"].argmax(1)
    par = m["parents"]
    n = len(JOINT_NAMES)
    L = np.tile(np.eye(3), (n, 1, 1))
    W = np.tile(np.eye(3), (n, 1, 1))
    ix = joint_index
    twist = {}
    for j in range(n):
        p = par[j]
        Wp = W[p] if p >= 0 else np.eye(3)
        Wj = Wp
        name = JOINT_NAMES[j]
        side, rest = name.split("_", 1) if "_" in name else ("", name)
        lat = np.array([-1.0 if side == "right" else 1.0, 0.0, 0.0])
        bone = target = None
        if side in ("left", "right"):
            if rest in ("hip", "knee"):
                a = np.deg2rad(LEG_ABDUCTION_DEG)
                bone = Jn[ix(f"{side}_{'knee' if rest == 'hip' else 'ankle'}")] - Jn[j]
                target = np.array([lat[0] * np.sin(a), 0.0, -np.cos(a)])
            elif rest in ("shoulder", "elbow"):
                bone, target = Jn[ix(f"{side}_{'elbow' if rest == 'shoulder' else 'wrist'}")] - Jn[j], lat
            elif rest == "wrist":
                bone, target = Jn[ix(f"{side}_middle1")] - Jn[j], lat
            elif rest[:-1] in _STRAIGHT_FINGERS:
                k = int(rest[-1])
                bone = (Jn[ix(f"{side}_{rest[:-1]}{k + 1}")] if k < 3 else Vn[dom == j].mean(0)) - Jn[j]
                target = lat
        if bone is not None:
            Wj = _rot_onto(_unit(Wp @ bone), target) @ Wp
        if side and rest == "ankle":
            Wj = np.eye(3)
        if side and rest == "wrist":
            nrm = np.cross(Jn[ix(f"{side}_index1")] - Jn[j], Jn[ix(f"{side}_pinky1")] - Jn[j])
            nrm = Wj @ _unit(nrm if side == "right" else -nrm)
            u = target
            a = nrm - (nrm @ u) * u
            want = np.array([0.0, 0.0, -1.0])
            ang = float(np.arctan2(np.cross(a, want) @ u, a @ want))
            Wj = Rotation.from_rotvec(ang * u).as_matrix() @ Wj
            twist[name] = round(float(np.degrees(ang)), 3)
        W[j] = Wj
        L[j] = Wp.T @ Wj
    info = {"wrist_twist_deg": twist, "joints": {}}
    for j in range(n):
        rv = Rotation.from_matrix(L[j]).as_rotvec()
        if np.linalg.norm(rv) > 1e-9:
            info["joints"][JOINT_NAMES[j]] = {"rotvec_deg": np.round(np.degrees(rv), 4).tolist(),
                                             "angle_deg": round(float(np.degrees(np.linalg.norm(rv))), 3)}
    return L, W, info


# =================================================================================================================
# geometry helpers. Copied in part from the internal tool that built the SOMA-X bodies (Apache-2.0, 2026-11-13): the
# bone-line capsule fit, the thigh / seated-buttocks hulls, interior points, the finger ROM / signed angle / limit and
# the hand length / breadth measures (cited per function)
# =================================================================================================================
def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fit_capsule(points: np.ndarray, origin: np.ndarray, direction: np.ndarray):
    """(p0, p1, r): a capsule along the bone line through `origin`, radius = median distance of the skin to the line,
    the axis spanning the 2nd-98th percentile along the bone shortened by the radius (p0 = p1: a sphere). From
    SOMA-X body builder."""
    d = _unit(direction)
    rel = points - origin
    t = rel @ d
    r = float(np.median(np.linalg.norm(rel - np.outer(t, d), axis=1)))
    lo, hi = np.percentile(t, [2, 98])
    a, b = lo + r, hi - r
    if a > b:
        a = b = 0.5 * (lo + hi)
    return origin + a * d, origin + b * d, r


def hull_points(points: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull
    return points[ConvexHull(points).vertices]


def flexion(deg: float) -> np.ndarray:
    """A hip flexed by `deg` (knee forward and up): a turn about -x in the native frame (and in SMPL-X's)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(-np.deg2rad(deg) * np.array([1.0, 0.0, 0.0])).as_matrix()


MIDLINE_M = 0.001                   # a thigh's seated hull keeps this far from the body's midline (SOMA-X builder)


def thigh_hull(seated: list[np.ndarray], rest: np.ndarray, hip: np.ndarray, cap, midline_x: float,
               degrees) -> np.ndarray:
    """A thigh's seated hull (points): its skin seated at each hip flexion turned back with the thigh about its hip
    joint, from the upper end-cap centre of the capsule fitted to its standing skin down, on its side of the midline.
    From the SOMA-X body builder."""
    p0, p1, _ = cap
    keep = (rest - p0) @ (p1 - p0) >= 0
    pts = np.concatenate([(skin[keep] - hip) @ flexion(d) + hip for skin, d in zip(seated, degrees)])
    side = np.sign(p0[0] - midline_x)
    return hull_points(pts[side * (pts[:, 0] - midline_x) >= MIDLINE_M])


def buttocks_hull(seated: list[np.ndarray], take: np.ndarray, hips: np.ndarray, degrees) -> np.ndarray:
    """The buttocks' seated hull (points): the skin `take` behind the hip joints' midpoint as a seat's front sees it
    with the thighs level (the pelvis reclined by 90 deg - flexion), and below it. From the SOMA-X
    body builder."""
    pts = []
    for skin, deg in zip(seated, degrees):
        a = np.deg2rad(90 - deg)
        front = np.array([0.0, -np.cos(a), -np.sin(a)])
        pts.append(skin[take & ((skin - hips) @ front < 0) & (skin[:, 2] < hips[2])])
    return hull_points(np.vstack(pts))


def interior_points(verts: np.ndarray, faces: np.ndarray, spacing: float, lo=None, hi=None) -> np.ndarray:
    """Centres of the grid cells (edge `spacing`) inside a closed, oriented triangle mesh (ray parity along z),
    optionally only in the box [lo, hi]. From the SOMA-X body builder (the box is ours)."""
    lo_ = verts.min(0) + spacing * np.array([0.5137, 0.4871, 0.5])
    tri = verts[faces]
    ix0 = np.ceil((tri[..., 0].min(1) - lo_[0]) / spacing).astype(int)
    ix1 = np.floor((tri[..., 0].max(1) - lo_[0]) / spacing).astype(int)
    iy0 = np.ceil((tri[..., 1].min(1) - lo_[1]) / spacing).astype(int)
    iy1 = np.floor((tri[..., 1].max(1) - lo_[1]) / spacing).astype(int)
    if lo is not None:
        ix0 = np.maximum(ix0, int(np.ceil((lo[0] - lo_[0]) / spacing)))
        iy0 = np.maximum(iy0, int(np.ceil((lo[1] - lo_[1]) / spacing)))
    if hi is not None:
        ix1 = np.minimum(ix1, int(np.floor((hi[0] - lo_[0]) / spacing)))
        iy1 = np.minimum(iy1, int(np.floor((hi[1] - lo_[1]) / spacing)))
    nx, ny = np.maximum(ix1 - ix0 + 1, 0), np.maximum(iy1 - iy0 + 1, 0)
    t = np.repeat(np.arange(len(faces)), nx * ny)
    k = np.arange(len(t)) - np.repeat(np.cumsum(nx * ny) - nx * ny, nx * ny)
    ix, iy = ix0[t] + k // ny[t], iy0[t] + k % ny[t]
    px, py = lo_[0] + ix * spacing, lo_[1] + iy * spacing
    a, b, c = tri[t, 0], tri[t, 1], tri[t, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    keep = det != 0
    a, b, c, det, px, py, ix, iy = a[keep], b[keep], c[keep], det[keep], px[keep], py[keep], ix[keep], iy[keep]
    u = ((px - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (py - a[:, 1])) / det
    v = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (px - a[:, 0]) * (b[:, 1] - a[:, 1])) / det
    hit = (u >= 0) & (v >= 0) & (u + v <= 1)
    z = (a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2]))[hit]
    column = (ix * (iy.max() + 1) + iy)[hit]
    order = np.lexsort((z, column))
    column, z, cx, cy = column[order], z[order], px[hit][order], py[hit][order]
    starts = np.r_[0, np.flatnonzero(np.diff(column)) + 1]
    counts = np.diff(np.r_[starts, len(column)])
    even = np.repeat(counts % 2 == 0, counts)
    pos = np.arange(len(column)) - np.repeat(starts, counts)
    enter = np.flatnonzero(even & (pos % 2 == 0))
    iz0 = np.ceil((z[enter] - lo_[2]) / spacing).astype(int)
    iz1 = np.floor((z[enter + 1] - lo_[2]) / spacing).astype(int)
    n = np.maximum(iz1 - iz0 + 1, 0)
    run = np.repeat(np.arange(len(enter)), n)
    iz = iz0[run] + np.arange(len(run)) - np.repeat(np.cumsum(n) - n, n)
    return np.c_[cx[enter][run], cy[enter][run], lo_[2] + iz * spacing]


# Finger joint limits for body.xml's v1 fingers, degrees (extension, flexion): the SOMA-X builder's ROM ([@ibrahim2024]
# MCP / PIP / DIP active ROM, [@white2018] thumb CMC, [@jenkins1998] thumb MCP / IP; MCP spread assumed 15 deg), the
# rest pose's own flexion subtracted (hands.limit), as c000's body.xml has them.
ROM = {"mcp": (-25.0, 85.0), "pip": (-15.0, 95.0), "dip": (-7.0, 83.0), "thumb_cmc_flex": (-19.5, 21.7),
       "thumb_cmc_abd": (-25.5, 25.5), "thumb_mcp": (0.0, 59.0), "thumb_ip": (0.0, 67.0), "mcp_abd": (-15.0, 15.0)}


def signed_angle(a, b, axis) -> float:
    return float(np.degrees(np.arctan2(np.cross(a, b) @ axis, a @ b)))


def rom_limit(rom, rest: float) -> tuple[float, float]:
    lo, hi = rom[0] - rest, rom[1] - rest
    return min(lo, 0.0), max(hi, 0.0)


# =================================================================================================================
# the generated subject
# =================================================================================================================
SKIN_SEATED_DEG = (60.0, 70.0, 80.0, 90.0)       # colliders.py's stored seated skin (as the SOMA-X skin export)
HULL_SEATED_DEG = (60.0, 65.0, 70.0, 75.0, 80.0)  # body.xml's seated thigh / buttocks hulls (SOMA-X builder)
SEATED_OWNERS = ("Hips", "Spine1", "LeftLeg", "RightLeg", "LeftShin", "RightShin")
CORR_GAIN = 4.0                     # arms-down blend shapes kept where >= 1/4 of a vertex's weight is the arm chain
# The arms-down pose of SMPL-X skins (colliders.py fits the chest, neck, clavicle and upper-arm capsules to it):
# drink_water's seated start on smplx/v1_1/neutral at its 0.41 m seat (poses.py seated_hands_under_table with the
# pelvis-tilt search widened to 30 deg and the ref-aware leg solve; generator 4, 2026-11-13), solved with the hull body
# (preset v2), the mean of the two sides (they agree within 0.3 deg): body.py's anatomical hinge angles (deg), as
# colliders.ARMS_DOWN_DEG is c000's. The hull body's start, not the capsule body's: the capsule body (v3; its own start:
# abduction 15.5, rotation 55.5) solves the arm against capsules that already sit inside the skin, and its posture hangs
# the upper arm 11 mm into the flank skin, so the chest fits 0.21 within 3 mm after the arms' keep-out stage (0.51 with
# these; the arm 3-4 mm into the flank). Not c000's angles (abduction 16, rotation 35): with them SMPL-X's upper arm
# sat up to 29 mm in the flank (generator 1).
_ARMS_DOWN = {"clav_elev": 0.0, "clav_prot": 0.0, "shoulder_flex": 17.9, "shoulder_abd": 20.3, "shoulder_rot": 70.0,
              "elbow_flex": 67.4, "forearm_pron": 21.1, "wrist_flex": -53.0, "wrist_dev": 17.7}
SMPLX_ARMS_DOWN_DEG = {"Right": dict(_ARMS_DOWN), "Left": dict(_ARMS_DOWN)}
VOXEL_BODY = 0.004                  # m: interior grid of the closed skin for the links' inertia
VOXEL_HAND = 0.0015                 # m: finer grid distal of the wrists (phalanges ~15 mm thick)
HAND_CUT_M = 0.008                  # the hand rig's skin is cut this far proximal of the wrist joint, perpendicular to
                                    # the forearm (SOMA's rig ends 6.6-8.2 mm proximal of its wrist)
KNUCKLE_BAND_M = 0.01               # hand breadth: skin within this of the knuckle line (SOMA-X builder)
CAPSULE_LINKS = ("Neck1", "Neck2") + tuple(f"{s}{l}" for s in ("Right", "Left") for l in ("Arm", "ForeArm", "Shin"))
LEFT_X_STEMS = ("Shoulder", "Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot", "ToeBase")   # left hinge x axis = -1 0 0
C000_EXCLUDES = (("Chest", "Neck2"), ("Neck1", "Head"), ("RightHandMiddle2", "RightHandRing2"),
                 ("LeftHandMiddle2", "LeftHandRing2"))
_LONG = ("Index", "Middle", "Ring", "Pinky")


def _limb(S: str) -> list[tuple[str, str]]:
    out = [(f"{S}Shoulder", "Chest"), (f"{S}Arm", f"{S}Shoulder"), (f"{S}ForeArm", f"{S}Arm"), (f"{S}Hand", f"{S}ForeArm"),
           (f"{S}HandThumb1", f"{S}Hand"), (f"{S}HandThumb2", f"{S}HandThumb1"), (f"{S}HandThumb3", f"{S}HandThumb2")]
    for f in _LONG:
        out += [(f"{S}Hand{f}2", f"{S}Hand"), (f"{S}Hand{f}3", f"{S}Hand{f}2"), (f"{S}Hand{f}4", f"{S}Hand{f}3")]
    return out


def _leg(S: str) -> list[tuple[str, str]]:
    return [(f"{S}Leg", "Hips"), (f"{S}Shin", f"{S}Leg"), (f"{S}Foot", f"{S}Shin"), (f"{S}ToeBase", f"{S}Foot")]


# body.xml's tree, depth first in c000's order (so link_names come out in the same order): (link, parent)
TREE = ([("Hips", None), ("Spine1", "Hips"), ("Spine2", "Spine1"), ("Chest", "Spine2"), ("Neck1", "Chest"),
         ("Neck2", "Neck1"), ("Head", "Neck2")] + _limb("Right") + _limb("Left") + _leg("Right") + _leg("Left"))
LINKS = tuple(n for n, _ in TREE)
PARENT = dict(TREE)


def link_of(name: str) -> str:
    """Topology joint -> the link carrying its skin (as colliders.link_of)."""
    if name in ("HeadEnd", "Jaw", "LeftEye", "RightEye"):
        return "Head"
    if name.endswith("ToeEnd"):
        return name.replace("ToeEnd", "ToeBase")
    return name


def subject_dir(sid: str) -> Path:
    return PEOPLE_DIR / VERSION / sid


def stem(sid: str) -> str:
    return f"{SET}_{VERSION}_{sid}"


def skin_file(sid: str) -> Path:
    return SKIN_DIR / f"{stem(sid)}.npz"


def topology_file(sid: str) -> Path:
    return SKIN_DIR / f"{stem(sid)}_topology.npz"


def rig_file(sid: str) -> Path:
    return SKIN_DIR / f"{stem(sid)}_hand_rig_right.npz"


def outputs(sid: str) -> list[Path]:
    d = subject_dir(sid)
    return [d / "body.xml", d / "subject.json", skin_file(sid), topology_file(sid), rig_file(sid)]


def gender_of(sid: str, gender: str | None = None) -> str:
    g = (gender or sid).lower()
    if g not in GENDERS:
        raise ValueError(f"SMPL-X subject id {sid!r}: use one of {tuple(GENDERS)} (the gendered models at betas 0)")
    return g


def model_key(gender: str, betas=None) -> dict:
    """What a generated subject's geometry is a function of: the model file (sha1; the arrays are not loaded), the
    gender, the betas, the geometry's generator (GEOMETRY_VERSION, recorded as `generator_version`). Every output
    carries it; masses (GENERATOR_VERSION) are not part of it."""
    path = model_file(gender)
    if not path.exists():
        raise FileNotFoundError(_missing_msg(gender))
    b = betas_vector(betas)
    return {"model_sha1": file_sha1(path), "gender": gender, "betas": [float(x) for x in b],
            "generator_version": GEOMETRY_VERSION}


def _key_str(key: dict) -> str:
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


class _Gen:
    """One SMPL-X body in the native frame: rest and posed skins, topology, ownership (build() writes the files)."""

    def __init__(self, sid: str, gender: str, betas=None):
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        import trimesh

        self.sid, self.gender = sid, gender
        self.m = m = load_model(gender)
        self.b = betas_vector(betas)
        # the rest pose: SMPL-X straightened into SOMA's T-pose (straighten), pose blend shapes on
        self.L_rest, self.W_rest, self.straight_info = straighten(m, self.b, symmetric=True)
        self.L_rest_s = np.array([local_from_native(R) for R in self.L_rest])        # (SMPL-X's frame)
        v, J, Rw = lbs(m, self.b, self.L_rest_s, pose_blend=True, symmetric=True)
        J_raw = shaped(m, self.b)[1]
        self.joint_shift = to_native(shaped(m, self.b, True)[1] - J_raw)            # symmetrize_joints' shift
        Vn, Jn = to_native(v), to_native(J)
        assert np.allclose(np.einsum("ab,jbc,dc->jad", TO_NATIVE, Rw, TO_NATIVE), self.W_rest, atol=1e-9)
        F = m["f"]
        nv = len(Vn)
        A = sp.coo_matrix((np.ones(F.size), (F.ravel(), np.roll(F, 1, 1).ravel())), shape=(nv, nv))
        _, lab = connected_components(A, directed=False)
        self.main = lab == np.argmax(np.bincount(lab))               # the skin; the other shells are the eyeballs
        self.inner = np.r_[~self.main, False]                        # (+ the mouth cap's centre vertex)
        self.shift = np.array([-Jn[0, 0], -Jn[0, 1], -Vn[self.main, 2].min()])
        Fm = F[self.main[F].all(1)]
        # the skin's one opening (the mouth): capped by a fan to an extra vertex at its centre (index nv)
        mesh = trimesh.Trimesh(Vn, Fm, process=False)
        e = mesh.edges_sorted
        bnd = e[trimesh.grouping.group_rows(e, require_count=1)]
        loops = _boundary_loops(bnd)
        if len(loops) != 1:
            raise ValueError(f"SMPL-X skin: expected one opening (the mouth), found {len(loops)}")
        self.loop = np.array(loops[0])
        fan = np.array([[self.loop[i], self.loop[(i + 1) % len(self.loop)], nv] for i in range(len(self.loop))])
        Vc = np.r_[Vn, Vn[self.loop].mean(0, keepdims=True)]
        test = trimesh.Trimesh(Vc, np.r_[Fm, fan], process=False)
        if not test.is_winding_consistent:
            fan = fan[:, ::-1]
        test = trimesh.Trimesh(Vc, np.r_[Fm, fan], process=False)
        if not (test.is_watertight and test.is_winding_consistent):
            raise ValueError("SMPL-X skin with the mouth capped is not watertight")
        if test.volume < 0:
            Fm, fan = Fm[:, ::-1], fan[:, ::-1]
        self.F_skin = np.r_[Fm, fan].astype(np.int64)                 # closed skin (no eyeballs)
        self.F_all = np.r_[self.F_skin, F[~self.main[F].all(1)]].astype(np.int64)
        self.nv = nv
        self.V = self.append_centre(Vn + self.shift)                  # (nv + 1, 3) rest skin
        self.J55 = Jn + self.shift
        W = m["weights"]
        self.W55 = np.r_[W, W[self.loop].mean(0, keepdims=True)]
        ix = joint_index
        self.neck2 = 0.5 * (self.J55[ix("neck")] + self.J55[ix("head")])
        u = _unit(self.J55[ix("head")] - self.J55[ix("neck")])
        W59 = np.zeros((nv + 1, len(TOPO_NAMES)))
        W59[:, :55] = self.W55
        above = (self.V - self.neck2) @ u > 0
        k2 = TOPO_NAMES.index("Neck2")
        W59[above, k2] = W59[above, ix("neck")]
        W59[above, ix("neck")] = 0.0
        self.W59 = W59
        self.dominant = W59.argmax(1)
        own = np.array([link_of(TOPO_NAMES[d]) for d in range(len(TOPO_NAMES))])[self.dominant]
        own[self.inner] = ""
        self.owner = own
        # topology joints: SMPL-X's 55 (link names), Neck2, and end points (tips of the head and toes)
        P = np.zeros((len(TOPO_NAMES), 3))
        P[:55] = self.J55
        for s in ("left", "right"):                   # thumb CMC pivot at the trapezium (THUMB_CMC_FRACTION)
            P[ix(f"{s}_thumb1")] = _thumb_cmc(P[ix(f"{s}_wrist")], P[ix(f"{s}_thumb1")], P[ix(f"{s}_thumb2")],
                                              P[ix(f"{s}_index1")])
        P[k2] = self.neck2
        P[TOPO_NAMES.index("HeadEnd")] = self.tip("Head", P[ix("head")], P[k2])
        for S in ("Left", "Right"):
            s = S.lower()
            P[TOPO_NAMES.index(f"{S}ToeEnd")] = self.tip(f"{S}ToeBase", P[ix(f"{s}_foot")], P[ix(f"{s}_ankle")])
        self.P59 = P
        par = np.r_[m["parents"], np.zeros(len(EXTRA), np.int64)]
        par[ix("head")] = k2
        par[k2] = ix("neck")
        par[TOPO_NAMES.index("HeadEnd")] = ix("head")
        par[TOPO_NAMES.index("LeftToeEnd")] = ix("left_foot")
        par[TOPO_NAMES.index("RightToeEnd")] = ix("right_foot")
        self.parents59 = par
        self.pos = {l: P[TOPO_NAMES.index(l)] for l in LINKS}

    # ---- helpers ------------------------------------------------------------------------------------------------
    def append_centre(self, X: np.ndarray) -> np.ndarray:
        return np.r_[X, X[self.loop].mean(0, keepdims=True)]

    def owned(self, link: str) -> np.ndarray:
        return self.V[self.owner == link]

    def tip(self, link: str, joint: np.ndarray, parent: np.ndarray) -> np.ndarray:
        """Where a segment with no joint beyond it ends: the far end of its skin straight on from its parent's bone
        (as the SOMA-X body builder)."""
        along = _unit(joint - parent)
        return joint + float(((self.owned(link) - joint) @ along).max()) * along

    def posed(self, local: dict[str, np.ndarray], blend_scale: np.ndarray | None = None):
        """The skin (nv+1, 3), SMPL-X's joints (55, 3) and their rotations G (55, 3, 3) relative to the rest pose (the
        links' world rotations: their frames are world-aligned at rest), native frame, for joint rotations {SMPL-X
        joint: native-frame local rotation relative to the rest pose, in rest-aligned frames} (as body.py's hinges
        give them). With the rest's world rotations W0: W_j = G_j W0_j, so SMPL-X's local rotation is
        W0_parent^T Q_j W0_j. Pose blend shapes on; blend_scale scales their change from the rest pose's."""
        L = self.L_rest.copy()
        par = self.m["parents"]
        for j, Q in local.items():
            k = joint_index(j)
            W0p = self.W_rest[par[k]] if par[k] >= 0 else np.eye(3)
            L[k] = W0p.T @ np.asarray(Q, float) @ self.W_rest[k]
        Ls = np.array([local_from_native(R) for R in L])
        v, tw, Rw = lbs(self.m, self.b, Ls, pose_blend=True, blend_ref=self.L_rest_s, symmetric=True,
                        blend_scale=None if blend_scale is None else blend_scale[:self.nv])
        G = np.einsum("ab,jbc,dc->jad", TO_NATIVE, Rw, TO_NATIVE) @ np.transpose(self.W_rest, (0, 2, 1))
        return self.append_centre(to_native(v) + self.shift), to_native(tw) + self.shift, G

    def seated(self, deg: float) -> np.ndarray:
        R = flexion(deg)
        return self.posed({"left_hip": R, "right_hip": R})[0]

    def armsdown_local(self) -> dict[str, np.ndarray]:
        """{SMPL-X joint: native local rotation} of the arms-down pose the trunk, clavicle, neck and upper-arm capsules
        are fitted to: SMPLX_ARMS_DOWN_DEG, body.py's anatomical hinges applied in order (as colliders.arms_down_local
        does for c000's ARMS_DOWN_DEG)."""
        from scipy.spatial.transform import Rotation
        from .body import BODY_JOINTS, mirror_axis
        jm = {"Shoulder": "collar", "Arm": "shoulder", "ForeArm": "elbow", "Hand": "wrist"}
        out = {}
        for S in ("Right", "Left"):
            for st, j in jm.items():
                R = np.eye(3)
                for jd in BODY_JOINTS[st]:
                    q = np.deg2rad(SMPLX_ARMS_DOWN_DEG[S].get(jd.suffix, jd.ref) - jd.ref)
                    R = R @ Rotation.from_rotvec(q * np.asarray(mirror_axis(jd.axis, S == "Left"), float)).as_matrix()
                out[f"{S.lower()}_{j}"] = R
        return out

    def arm_flank_depth(self, V: np.ndarray, S: str) -> float:
        """How far (m) side S's upper-arm skin lies behind the trunk's (Spine1, Spine2, Chest) skin surface: arm
        vertices within 3 cm of trunk skin, signed by the nearest trunk vertex's normal."""
        import trimesh
        from scipy.spatial import cKDTree
        N = np.asarray(trimesh.Trimesh(V, self.F_skin, process=False).vertex_normals)
        trunk = np.where(np.isin(self.owner, ("Spine1", "Spine2", "Chest")))[0]
        arm = np.where(self.owner == f"{S}Arm")[0]
        d, i = cKDTree(V[trunk]).query(V[arm])
        near = d < 0.03
        if not near.any():
            return 0.0
        s = np.einsum("ij,ij->i", V[arm[near]] - V[trunk[i[near]]], N[trunk[i[near]]])
        return float(max(0.0, -s.min()))

    def armsdown_share(self) -> np.ndarray:
        """Per-vertex factor on the arms-down pose's blend shapes: CORR_GAIN x the clavicle / arm chain's weight share,
        at most 1 (the SOMA-X skin export's rule for SOMA's correctives)."""
        chain = [i for i, n in enumerate(JOINT_NAMES) if n.split("_", 1)[0] in ("left", "right")
                 and n.split("_", 1)[1].rstrip("123") in ("collar", "shoulder", "elbow", "wrist") + _FINGERS]
        return np.clip(CORR_GAIN * self.W55[:, chain].sum(1), 0.0, 1.0)

    def armsdown(self):
        """(skin, joints (59,3), world rotations (59,3,3)) in the arms-down pose (armsdown_local), the blend shapes
        kept where the clavicle / arm chain skins the vertex (x CORR_GAIN times its weight share, at most 1), as
        the SOMA-X skin export does for SOMA's correctives."""
        local = self.armsdown_local()
        V, J, Rw = self.posed(local, blend_scale=self.armsdown_share())
        J59 = np.zeros((len(TOPO_NAMES), 3))
        R59 = np.tile(np.eye(3), (len(TOPO_NAMES), 1, 1))
        J59[:55], R59[:55] = J, Rw
        for k in range(55, len(TOPO_NAMES)):
            p = self.parents59[k]
            R59[k] = Rw[p]
            J59[k] = J[p] + Rw[p] @ (self.P59[k] - self.P59[p])
        return V, J59, R59


def _boundary_loops(bnd: np.ndarray) -> list[list[int]]:
    nxt: dict[int, list[int]] = {}
    for a, b in bnd:
        nxt.setdefault(int(a), []).append(int(b))
        nxt.setdefault(int(b), []).append(int(a))
    seen, loops = set(), []
    for s in nxt:
        if s in seen:
            continue
        loop, prev = [s], None
        seen.add(s)
        while True:
            cand = [x for x in nxt[loop[-1]] if x != prev and (x not in seen or x == s)]
            if not cand or cand[0] == s:
                break
            prev = loop[-1]
            loop.append(cand[0])
            seen.add(cand[0])
        loops.append(loop)
    return loops


# =================================================================================================================
# body.xml
# =================================================================================================================
def _f(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def _quat_z_to(d: np.ndarray) -> np.ndarray:
    """wxyz quaternion turning +z onto unit d."""
    z = np.array([0.0, 0.0, 1.0])
    c = float(z @ d)
    if c < -1 + 1e-12:
        return np.array([0.0, 1.0, 0.0, 0.0])
    ax = np.cross(z, d)
    q = np.r_[1.0 + c, ax]
    return q / np.linalg.norm(q)


def _capsule_geom(name: str, p0, p1, r: float, origin) -> str:
    """c000's capsule format (size "r half-length", pos, quat: hand.py's subject_dims reads it); a sphere if p0 = p1."""
    c = 0.5 * (np.asarray(p0) + np.asarray(p1)) - origin
    L = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
    if L < 1e-9:
        return f'<geom name="{name}" size="{r:.9g}" pos="{_f(c)}"/>'
    q = _quat_z_to((np.asarray(p1) - np.asarray(p0)) / L)
    return f'<geom name="{name}" size="{r:.9g} {0.5 * L:.9g}" pos="{_f(c)}" quat="{_f(q)}" type="capsule"/>'


def _inertial(pts: np.ndarray, w: float, origin: np.ndarray, voxel_vol: np.ndarray) -> tuple[str, float]:
    """<inertial> (pos, quat, mass, diaginertia: principal axes) of grid cells pts (N,3) of mass w * voxel_vol (N,)."""
    mass = w * voxel_vol
    M = float(mass.sum())
    c = (mass[:, None] * pts).sum(0) / M
    r = pts - c
    I = np.eye(3) * (mass * (r * r).sum(1)).sum() - (mass[:, None] * r).T @ r
    I += np.eye(3) * (mass * np.cbrt(voxel_vol) ** 2).sum() / 6.0           # each cell's own inertia
    ev, R = np.linalg.eigh(I)
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    from scipy.spatial.transform import Rotation
    x, y, zq, wq = Rotation.from_matrix(R).as_quat()
    return (f'<inertial pos="{_f(c - origin)}" quat="{_f([wq, x, y, zq])}" mass="{M:.9g}" '
            f'diaginertia="{_f(ev)}"/>'), M


def _finger_joints(g: _Gen, S: str) -> tuple[dict[str, list[tuple]], dict[str, dict]]:
    """body.xml's v1 finger hinges per link ({link: [(suffix, axis, (lo, hi) deg)]}) and the digit geometry (points,
    tip lengths). Axes from the hand's geometry (as the SOMA-X body builder): a digit flexes about the axis
    across its bone and the direction it curls toward (the palm's normal for a finger, the palm's centre for the
    thumb) and spreads about the third; limits = ROM minus the rest pose's own flexion (hands.limit)."""
    p = g.pos
    H = f"{S}Hand"
    wrist = p[H]
    n = _unit(np.cross(p[f"{H}Index2"] - wrist, p[f"{H}Pinky2"] - wrist))
    palmar = n if S == "Right" else -n
    radial = _unit(p[f"{H}Index2"] - p[f"{H}Pinky2"])
    palm_centre = np.mean([wrist] + [p[f"{H}{f}2"] for f in _LONG], axis=0) + 0.02 * palmar
    out, digits = {}, {}
    for digit in ("Thumb",) + _LONG:
        links = [f"{H}{digit}{k}" for k in ((1, 2, 3) if digit == "Thumb" else (2, 3, 4))]
        tip = g.tip(links[2], p[links[2]], p[links[1]])
        pts = [p[l] for l in links] + [tip]
        digits[digit] = {"links": links, "points": pts, "tip_len": float(np.linalg.norm(tip - pts[2]))}
        for k, link in enumerate(links):
            bone = _unit(pts[k + 1] - pts[k])
            toward = palmar if digit != "Thumb" else palm_centre - pts[k]
            flex = _unit(np.cross(bone, toward))
            if k > 0:
                before = pts[k] - pts[k - 1]
            elif digit != "Thumb":
                before = pts[0] - wrist
            else:
                before = None
            rest = signed_angle(before, bone, flex) if before is not None else 0.0
            key = {("Thumb", 0): "thumb_cmc_flex", ("Thumb", 1): "thumb_mcp", ("Thumb", 2): "thumb_ip"}.get(
                (digit, k), ("mcp", "pip", "dip")[k])
            hinges = []
            if k == 0:
                spread = _unit(np.cross(flex, bone))
                lift = radial if digit != "Thumb" else palmar
                spread = spread if np.cross(spread, bone) @ lift > 0 else -spread
                hinges.append(("abd", spread, ROM["mcp_abd"] if digit != "Thumb" else ROM["thumb_cmc_abd"]))
            hinges.append(("flex", flex, rom_limit(ROM[key], rest)))
            out[link] = hinges
    return out, digits


# Inertia: which link owns a cell of the body's interior. Segment boundaries through joint centres, as in
# segment-inertia studies (Dempster 1955; de Leva 1996 takes joint centres as the end points): a link owns no volume
# proximal of its joint plane, and its parent none beyond it, for these links (the plane through the joint,
# perpendicular to the parent's bone). The thighs follow de Leva's definition (hip joint centre to knee joint centre):
# each is cut by the plane through its hip joint centre perpendicular to its axis (horizontal in the straight T-pose),
# on its own side of the midline, so the lower buttocks and the groin below it are thigh whatever SMPL-X's skin
# segmentation says. Between the planes the cell goes to the link of the nearest skin vertex that may own it (SMPL-X's
# own segmentation: dominant joints), so e.g. the shoulder girdle keeps the skin SMPL-X gives the collar, not the
# lateral rib cage, and the heel is foot. (Mass only: colliders keep SMPL-X's ownership.)
PLANE_LINKS = ("Spine1", "Neck1", "Neck2", "Head") + tuple(
    f"{s}{l}" for s in ("Right", "Left") for l in ("Leg", "Shin", "Foot", "ToeBase", "Arm", "ForeArm", "Hand"))
BONE_END = {"Hips": "Spine1", "Spine1": "Spine2", "Spine2": "Chest", "Chest": "Neck1", "Neck1": "Neck2",
            "Neck2": "Head", "Head": "HeadEnd"} | {
    f"{s}{a}": f"{s}{b}" for s in ("Right", "Left") for a, b in (
        ("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Leg", "Shin"), ("Shin", "Foot"),
        ("Foot", "ToeBase"), ("ToeBase", "ToeEnd"))}


def _point(g: _Gen, name: str) -> np.ndarray:
    return g.P59[TOPO_NAMES.index(name)] if name in TOPO_NAMES else g.pos[name]


def joint_planes(g: _Gen) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{link: (joint position, unit normal pointing distally)} of PLANE_LINKS."""
    out = {}
    for link in PLANE_LINKS:
        if link.endswith("Leg"):
            n = _unit(g.pos[link.replace("Leg", "Shin")] - g.pos[link])      # the thigh's axis (vertical at rest)
        else:
            par = PARENT[link]
            n = _unit(_point(g, BONE_END[par]) - g.pos[par])
        out[link] = (g.pos[link], n)
    return out


def cell_owner(g: _Gen, X: np.ndarray, k0: int = 48, chunk: int = 40000) -> tuple[np.ndarray, int]:
    """(link per cell (N,), number of cells decided by the nearest bone instead): see PLANE_LINKS."""
    from scipy.spatial import cKDTree
    planes = joint_planes(g)
    li = {l: i for i, l in enumerate(LINKS)}
    skin = np.where(g.owner != "")[0]
    own_idx = np.array([li[o] for o in g.owner[skin]])
    tree = cKDTree(g.V[skin])
    anc = {l: [a for a in _ancestors(l) if a in planes] for l in LINKS}
    out = np.empty(len(X), np.int64)
    n_fb = 0
    mid = 0.5 * (g.pos["RightLeg"][0] + g.pos["LeftLeg"][0])
    for s in range(0, len(X), chunk):
        Q = X[s:s + chunk]
        beyond = {c: (Q - o) @ n >= 0 for c, (o, n) in planes.items()}
        for c in ("RightLeg", "LeftLeg"):                         # a thigh's plane acts on its own side only
            beyond[c] &= (Q[:, 0] <= mid) if c == "RightLeg" else (Q[:, 0] >= mid)
        cand = np.ones((len(Q), len(LINKS)), bool)
        for c, b in beyond.items():
            cand[b, li[PARENT[c]]] = False
        for l in LINKS:
            for a in ([l] if l in planes else []) + anc[l]:
                cand[~beyond[a], li[l]] = False
        res = np.full(len(Q), -1)
        todo = np.arange(len(Q))
        for k in (k0, 512):
            if not len(todo):
                break
            _, nb = tree.query(Q[todo], k=k)
            o = own_idx[nb]
            ok = np.take_along_axis(cand[todo], o, 1)
            has = ok.any(1)
            res[todo[has]] = o[has, np.argmax(ok[has], 1)]
            todo = todo[~has]
        if len(todo):                                            # nearest candidate bone (the SOMA-X builder's rule)
            n_fb += len(todo)
            a = np.array([g.pos[l] for l in LINKS])
            b = np.array([_point(g, BONE_END[l]) if l in BONE_END else g.pos[l] for l in LINKS])
            ab = b - a
            P = Q[todo]
            t = np.clip(((P[:, None] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
            d = np.linalg.norm(P[:, None] - (a + t[..., None] * ab), axis=-1)
            res[todo] = np.argmin(np.where(cand[todo], d, np.inf), 1)
        out[s:s + chunk] = res
    return np.array(LINKS)[out], n_fb


def mirror_link(link: str) -> str:
    return "Left" + link[5:] if link.startswith("Right") else "Right" + link[4:] if link.startswith("Left") else link


def cell_owner_mirrored(g: _Gen, X: np.ndarray) -> tuple[np.ndarray, int]:
    """cell_owner, mirror-symmetric (generator 5): a cell on the left (x > 0) gets the mirror image of the owner of its
    mirror point (-x, y, z), so left and right links own mirror-image regions. SMPL-X's skin is mirror-symmetric to
    ~0.01 mm but its skinning weights are not quite (137 skin vertices' dominant joints differ from their mirror's);
    with each side's own ownership the clavicle links' masses differed by 17 % (1.22 / 1.04 kg)."""
    left = X[:, 0] > 0
    Xe = X.copy()
    Xe[left, 0] *= -1.0
    own, n_fb = cell_owner(g, Xe)
    u, inv = np.unique(own[left], return_inverse=True)
    own[left] = np.array([mirror_link(str(x)) for x in u])[inv]
    return own, n_fb


def _ancestors(link: str) -> list[str]:
    out, a = [], PARENT[link]
    while a is not None:
        out.append(a)
        a = PARENT[a]
    return out


def interior_cells(g: _Gen) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]:
    """The closed skin's interior as grid cells for the links' inertia: (centres (N,3), volumes (N,) summing to the
    skin's exact volume, owning link (N,), cells decided by the nearest bone, exact volume m^3, cell volume scale). A
    4 mm grid, 1.5 mm distal of 2 cm proximal of the wrists; mirror-symmetric (generator 6: the right half's cells and
    their mirror images; the grid is offset in x, so the two sides' cells differed: the shanks' masses by 0.8 %; the
    skin is mirror-symmetric to ~0.01 mm); owners by cell_owner_mirrored."""
    V, Fc = g.V, g.F_skin
    vol_exact = float(np.einsum("ij,ij->", V[Fc[:, 0]], np.cross(V[Fc[:, 1]], V[Fc[:, 2]])) / 6.0)
    coarse = interior_points(V, Fc, VOXEL_BODY)
    keep_c = np.ones(len(coarse), bool)
    fine = []
    ix = joint_index
    for s in ("right", "left"):
        w, e = g.J55[ix(f"{s}_wrist")], g.J55[ix(f"{s}_elbow")]
        u = _unit(w - e)
        region = lambda X, w=w, u=u: (X - w) @ u >= -0.02
        keep_c &= ~region(coarse)
        hv = V[region(V) & ~g.inner]
        lo, hi = hv.min(0) - 0.005, hv.max(0) + 0.005
        pts = interior_points(V, Fc, VOXEL_HAND, lo[:2], hi[:2])
        fine.append(pts[region(pts)])
    fine = np.vstack(fine)
    X = np.vstack([coarse[keep_c], fine])
    vv = np.r_[np.full(keep_c.sum(), VOXEL_BODY ** 3), np.full(len(fine), VOXEL_HAND ** 3)]
    r = X[:, 0] < 0
    X = np.vstack([X[r], X[r] * np.array([-1.0, 1.0, 1.0])])
    vv = np.r_[vv[r], vv[r]]
    scale = vol_exact / vv.sum()
    vv = vv * scale
    vown, n_fallback = cell_owner_mirrored(g, X)
    return X, vv, vown, int(n_fallback), vol_exact, float(scale)


def _body_xml(g: _Gen) -> tuple[str, dict]:
    """body.xml (c000's layout) and build info (masses, geoms, checks)."""
    from scipy.spatial import cKDTree
    info: dict = {"masses": {}, "geoms": {}}
    pos = g.pos
    V = g.V
    # ---- seated skins (thigh / buttocks hulls) -----------------------------------------------------------------
    seated = {d: g.seated(d) for d in HULL_SEATED_DEG}
    g.seated_cache = seated
    geoms: dict[str, list[str]] = {l: [] for l in LINKS}
    meshes: list[str] = []

    def add_hull(link: str, k: int, pts: np.ndarray):
        name = f"{link}_{k}"
        meshes.append(f'<mesh name="{name}" vertex="{_f(pts - pos[link])}" inertia="convex"/>')
        geoms[link].append(f'<geom name="{name}" type="mesh" mesh="{name}"/>')
        info["geoms"][name] = {"type": "mesh", "n_verts": int(len(pts))}

    child = {"Neck1": "Neck2", "Neck2": "Head", "Arm": "ForeArm", "ForeArm": "Hand", "Shin": "Foot", "Leg": "Shin"}
    caps = {}
    for link in LINKS:
        st = link.removeprefix("Left").removeprefix("Right")
        side = link[:len(link) - len(st)]
        if link in CAPSULE_LINKS or st == "Leg":
            caps[link] = fit_capsule(g.owned(link), pos[link], pos[side + child[st]] - pos[link])
    # standing hulls (every hull vertex is a skin vertex)
    for link in LINKS:
        st = link.removeprefix("Left").removeprefix("Right")
        if link.startswith(("RightHand", "LeftHand")) and st != "Hand":
            continue
        if link in CAPSULE_LINKS:
            p0, p1, r = caps[link]
            geoms[link].append(_capsule_geom(f"{link}_0", p0, p1, r, pos[link]))
            info["geoms"][f"{link}_0"] = {"type": "capsule" if np.linalg.norm(p1 - p0) > 1e-9 else "sphere",
                                          "radius": r}
        elif st != "Leg":
            add_hull(link, 0, hull_points(g.owned(link)))
    # seated: thighs (hull of the seated skin turned back with the thigh) and the buttocks (second pelvis hull)
    midline_x = float(np.mean([pos[t][0] for t in ("LeftLeg", "RightLeg")]))
    take = g.owner == "Hips"
    degs = list(HULL_SEATED_DEG)
    for t in ("RightLeg", "LeftLeg"):
        own = g.owner == t
        hull = thigh_hull([seated[d][own] for d in degs], V[own], pos[t], caps[t], midline_x, degs)
        add_hull(t, 0, hull)
        p0, p1, _ = caps[t]
        take |= own & ~((V - p0) @ (p1 - p0) >= 0)
    hips_mid = np.mean([pos[t] for t in ("LeftLeg", "RightLeg")], axis=0)
    add_hull("Hips", 1, buttocks_hull([seated[d] for d in degs], take, hips_mid, degs))
    # fingers: a capsule per phalanx along its bone; the distal one ends at the fingertip + 0.2 mm (hand.py's
    # subject_dims reads fingertip lengths from it and subtracts 0.2 mm)
    fj, digits = {}, {}
    for S in ("Right", "Left"):
        j, d = _finger_joints(g, S)
        fj.update(j)
        digits[S] = d
        for digit, dd in d.items():
            pts = dd["points"]
            for k, link in enumerate(dd["links"]):
                p0, p1, r = fit_capsule(g.owned(link), pts[k], pts[k + 1] - pts[k])
                if k == 2:
                    u = _unit(pts[3] - pts[2])
                    b = dd["tip_len"] + 0.0002 - r
                    a = min(float((p0 - pts[2]) @ u), b)
                    p0, p1 = pts[2] + a * u, pts[2] + b * u
                geoms[link].append(_capsule_geom(f"{link}_0", p0, p1, r, pts[k]))
                info["geoms"][f"{link}_0"] = {"type": "capsule", "radius": r}
    info["digits"] = {S: {k: {"tip_len": v["tip_len"]} for k, v in d.items()} for S, d in digits.items()}
    # ---- inertia: the closed skin's interior, each cell to a link (cell_owner) ---------------------------------------
    X, vv, vown, n_fallback, vol_exact, scale = interior_cells(g)
    # densities: Dempster's regional pattern, scaled to the whole-body mass (whole_body_mass; DEMPSTER_DENSITY)
    vol = {link: float(vv[vown == link].sum()) for link in LINKS}
    stature = float(np.ptp(V[g.owner != ""][:, 2]))
    wb = whole_body_mass(vol_exact, stature, SEX[g.gender], AGE)
    k = wb["mass_kg"] / sum(DEMPSTER_DENSITY[_region(l)] * v for l, v in vol.items())
    rho = {l: k * DEMPSTER_DENSITY[_region(l)] for l in LINKS}
    inertials, total = {}, 0.0
    for link in LINKS:
        sel = vown == link
        if sel.sum() < 8:
            raise ValueError(f"SMPL-X {g.sid}: link {link} owns only {sel.sum()} interior cells")
        inertials[link], mass = _inertial(X[sel], rho[link], pos[link], vv[sel])
        info["masses"][link] = mass
        total += mass
    info.update(volume_m3=vol_exact, mass_kg=total, voxel_scale=scale, n_cells=int(len(X)),
                n_cells_bone_fallback=int(n_fallback), whole_body=wb, density_scale=k,
                region_density={r: k * d for r, d in DEMPSTER_DENSITY.items()},
                dempster_mass_kg=sum(DEMPSTER_DENSITY[_region(l)] * v for l, v in vol.items()),
                segment_volume_m3=vol)
    # ---- joints ---------------------------------------------------------------------------------------------------
    jxml: dict[str, list[str]] = {l: [] for l in LINKS}
    jxml["Hips"].append('<joint name="Hips" type="free"/>')
    for link in LINKS[1:]:
        st = link.removeprefix("Left").removeprefix("Right")
        if link in fj:
            for suf, axis, (lo, hi) in fj[link]:
                jxml[link].append(f'<joint name="{link}_{suf}" range="{_f(np.deg2rad([lo, hi]))}" armature="0.001" '
                                  f'damping="0.05" axis="{_f(axis)}" limited="true"/>')
            continue
        xa = "-1 0 0" if link.startswith("Left") and st in LEFT_X_STEMS else "1 0 0"
        jxml[link] += [f'<joint name="{link}_x" armature="0.02" damping="2" axis="{xa}"/>',
                       f'<joint name="{link}_y" armature="0.02" damping="2" axis="0 1 0"/>',
                       f'<joint name="{link}_z" armature="0.02" damping="2"/>']
    # ---- assemble ---------------------------------------------------------------------------------------------------
    kids: dict[str, list[str]] = {l: [] for l in LINKS}
    for l, p in TREE:
        if p:
            kids[p].append(l)

    def body(l: str, ind: str) -> list[str]:
        rel = pos[l] - (pos[PARENT[l]] if PARENT[l] else 0.0)
        out = [f'{ind}<body name="{l}" pos="{_f(rel)}">', f"{ind}  {inertials[l]}"]
        out += [f"{ind}  {x}" for x in jxml[l] + geoms[l]]
        for c in kids[l]:
            out += body(c, ind + "  ")
        out.append(f"{ind}</body>")
        return out

    def assemble(excl):
        return "\n".join([f'<mujoco model="{stem(g.sid)}">', '  <compiler angle="radian"/>', "", "  <asset>",
                          *(f"    {x}" for x in meshes), "  </asset>", "", "  <worldbody>", *body("Hips", "    "),
                          "  </worldbody>", "", "  <contact>",
                          *(f'    <exclude body1="{a}" body2="{b}"/>' for a, b in excl), "  </contact>",
                          "</mujoco>", ""])

    # excludes: bodies whose shapes already touch at the rest pose, except a left with a right one (as the
    # SOMA-X body builder), and c000's pairs
    import mujoco
    mm = mujoco.MjModel.from_xml_string(assemble([]))
    dd = mujoco.MjData(mm)
    mujoco.mj_forward(mm, dd)
    pairs, lr = set(), {}
    for c in dd.contact[:dd.ncon]:
        a, b = sorted(mm.body(mm.geom_bodyid[gid]).name for gid in (c.geom1, c.geom2))
        if {a[:4], b[:4]} == {"Left", "Righ"}:
            lr[(a, b)] = min(lr.get((a, b), 0.0), float(c.dist))
        else:
            pairs.add((a, b))
    pairs |= {tuple(sorted(p)) for p in C000_EXCLUDES}
    info["excludes"] = sorted(pairs)
    info["left_right_rest_overlaps_mm"] = {f"{a}-{b}": round(-d * 1000, 2) for (a, b), d in lr.items()}
    return assemble(sorted(pairs)), info


# =================================================================================================================
# measurements (subject.json)
# =================================================================================================================
def hand_length(g: _Gen, S: str) -> float:
    """Wrist joint to the tip of the straightened middle finger (m), ANSUR's definition as the SOMA-X body
    builder measures it: the joint chain plus the skin beyond the last joint."""
    H = f"{S}Hand"
    chain = [g.pos[H], g.pos[f"{H}Middle2"], g.pos[f"{H}Middle3"], g.pos[f"{H}Middle4"]]
    tip = g.tip(f"{H}Middle4", chain[3], chain[2])
    return float(sum(np.linalg.norm(b - a) for a, b in zip(chain, chain[1:])) + np.linalg.norm(tip - chain[3]))


def hand_breadth(g: _Gen, S: str) -> float:
    """Width across the knuckles (m), ANSUR's definition as the SOMA-X body builder measures it: the extent along
    index-pinky of the palm and proximal-phalanx skin within KNUCKLE_BAND_M of the line through the index and little
    MCP joints, the skin clipped to the band as a surface."""
    H = f"{S}Hand"
    index, pinky = g.pos[f"{H}Index2"], g.pos[f"{H}Pinky2"]
    radial = _unit(index - pinky)
    ax = g.pos[f"{H}Middle2"] - g.pos[H]
    ax = _unit(ax - (ax @ radial) * radial)
    owners = [H] + [f"{H}{f}2" for f in _LONG]
    F = g.F_skin[np.isin(g.owner[g.F_skin], owners).all(1)]
    along, across = (g.V - index) @ ax, g.V @ radial
    a, b = F.ravel(), np.roll(F, -1, axis=1).ravel()
    pts = [across[a][np.abs(along[a]) <= KNUCKLE_BAND_M]]
    for plane in (-KNUCKLE_BAND_M, KNUCKLE_BAND_M):
        da, db = along[a] - plane, along[b] - plane
        c = da * db < 0
        pts.append(across[a[c]] + da[c] / (da[c] - db[c]) * (across[b[c]] - across[a[c]]))
    return float(np.ptp(np.concatenate(pts)))


def popliteal_height(V: np.ndarray, owner: np.ndarray, knee: np.ndarray, S: str, band=(0.03, 0.08)) -> float:
    """Seated popliteal height (m; ANSUR: floor to the thigh's underside just behind the knee, knee at 90 deg, shank
    vertical, foot flat) from the standing skin: the knee joint's height minus how far the thigh skin 3-8 cm above the
    knee reaches behind it (that skin is the underside once the thigh is level). A seat at this height carries the
    thighs without lifting the feet (drink_water's 0.40 m chair was c000's)."""
    sel = (owner == f"{S}Leg") & (V[:, 2] >= knee[2] + band[0]) & (V[:, 2] <= knee[2] + band[1])
    return float(knee[2] - (V[sel, 1] - knee[1]).max())


def _asymmetry(g: _Gen) -> dict:
    """Left vs right at the rest pose: bone lengths (cm, R / L) and how far each left link origin is from the mirrored
    right one (mm; mirror x -> -x)."""
    p = g.pos
    bones = {"clavicle": ("Shoulder", "Arm"), "humerus": ("Arm", "ForeArm"), "forearm": ("ForeArm", "Hand"),
             "hand_to_middle_mcp": ("Hand", "HandMiddle2"), "thigh": ("Leg", "Shin"), "shank": ("Shin", "Foot"),
             "foot_to_toe_joint": ("Foot", "ToeBase")}
    out = {"bone_length_cm_R_L": {k: [round(100 * float(np.linalg.norm(p[S + b] - p[S + a])), 3) for S in ("Right", "Left")]
                                  for k, (a, b) in bones.items()}}
    M = np.array([-1.0, 1.0, 1.0])
    mir = {l.removeprefix("Left"): round(1000 * float(np.linalg.norm(p[l] - M * p["Right" + l.removeprefix("Left")])), 2)
           for l in LINKS if l.startswith("Left")}
    out["mirrored_origin_diff_mm"] = {k: mir[k] for k in ("Shoulder", "Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot",
                                                          "ToeBase")}
    out["mirrored_origin_diff_mm"]["fingers_max"] = max(v for k, v in mir.items() if k.startswith("Hand") and k != "Hand")
    return out


def _rest_kinks(g: _Gen) -> dict:
    """Angles (deg) between consecutive limb bones at the rest pose (qpos0), and the bones' directions (SMPL-X's zero
    pose had elbows kinked 6.9 / 22.7 deg, knees 9.1 / 14.7: neutral model; straighten() removes them)."""
    out = {}
    p = g.pos
    dg = lambda x: round(float(np.degrees(x)), 2)
    for S in ("Right", "Left"):
        s = S.lower()
        for name, a, b, c in (("elbow", "Arm", "ForeArm", "Hand"), ("knee", "Leg", "Shin", "Foot")):
            u, w = _unit(p[S + b] - p[S + a]), _unit(p[S + c] - p[S + b])
            out[f"{s}_{name}_kink_deg"] = dg(np.arccos(np.clip(u @ w, -1, 1)))
        h = _unit(p[S + "ForeArm"] - p[S + "Arm"])
        out[f"{s}_humerus_below_horizontal_deg"] = dg(np.arcsin(-h[2]))
        out[f"{s}_humerus_backward_deg"] = dg(np.arcsin(h[1]))
        t = _unit(p[S + "Shin"] - p[S + "Leg"])
        out[f"{s}_thigh_abduction_deg"] = dg(np.arctan2(abs(t[0]), -t[2]))
        out[f"{s}_thigh_forward_deg"] = dg(np.arctan2(-t[1], -t[2]))
    return out


# =================================================================================================================
# the hand rig (hand.py's v2 hand = SMPL-X's own right hand)
# =================================================================================================================
# The thumb's CMC (trapeziometacarpal) pivot. SMPL-X's thumb1 joint sits mid-metacarpal: on the neutral body 51 mm
# from the wrist with a 30 mm "metacarpal" (SOMA's rig: 38 mm from the wrist, metacarpal 42 mm; anatomical first
# metacarpal ~45 mm), so the metacarpal turned about the wrong point, the thumb tip's workspace was ~10 mm short (it
# could not reach the little finger: hoigenbench/sim/hand.py THUMB_V3, 2026-11-13) and the thenar
# skin swept about a point inside the eminence. The pivot is moved proximally along the metacarpal's line (the MCP
# stays) to the distance from the wrist at which the index CMC sits: THUMB_CMC_FRACTION x wrist -> index MCP, SOMA's
# own proportion (its thumb CMC 37.7 mm and index CMC 37.6 mm from the wrist, index MCP 94.3 mm: 0.400). The skin
# weights of thumb1 are unchanged; only its rotation centre moves (GEOMETRY_VERSION 5).
THUMB_CMC_FRACTION = 0.40


def _thumb_cmc(wrist: np.ndarray, thumb1: np.ndarray, thumb2: np.ndarray, index_mcp: np.ndarray) -> np.ndarray:
    """The CMC pivot on the line thumb2 -> thumb1 (and beyond) at THUMB_CMC_FRACTION x |index_mcp - wrist| from the
    wrist; thumb1 itself if that sphere does not meet the line."""
    u = _unit(thumb1 - thumb2)
    a = thumb2 - wrist
    d = THUMB_CMC_FRACTION * float(np.linalg.norm(index_mcp - wrist))
    disc = float(a @ u) ** 2 - float(a @ a) + d * d
    if disc < 0.0:
        return thumb1
    t = -float(a @ u) - math.sqrt(disc)                 # the near root: first crossing of the sphere from the MCP
    return thumb2 + t * u if t > 0.0 else thumb1


def _soma_cmc_coords() -> dict[str, np.ndarray]:
    """Where SOMA's right-hand rig puts each finger's metacarpal base (Index1 .. Pinky1), relative to the wrist and
    that finger's MCP joint: (along wrist->MCP, across, palmar) / |wrist->MCP| in a palm frame (bind pose)."""
    from . import hand as H
    r = np.load(H.RIG_FILE)
    P = r["bind_pose_world"][:, :3, 3] - r["bind_pose_world"][0, :3, 3]
    return {f: _palm_coords(P, f) @ (P[H.JOINTS.index(f + "1")] - P[0]) / np.linalg.norm(P[H.JOINTS.index(f + "2")])
            for f in _LONG}


def _palm_coords(P: np.ndarray, f: str) -> np.ndarray:
    """Rows: the palm frame of finger f (along wrist->MCP, across, palmar normal) for 25 rig joints P (wrist at 0)."""
    from . import hand as H
    eu = _unit(P[H.JOINTS.index(f + "2")] - P[0])
    n = H.palm_normal(P)
    n = _unit(n - (n @ eu) * eu)
    return np.array([eu, np.cross(n, eu), n])


def _clip_plane(V: np.ndarray, F: np.ndarray, W: np.ndarray, p: np.ndarray, u: np.ndarray):
    """The mesh (V, F, per-vertex weights W) cut by the plane through p with normal u, keeping (x - p).u >= 0; faces
    across the plane are clipped (Sutherland-Hodgman, orientation kept) with new vertices on the plane shared by
    neighbouring faces, so the cut edge is one planar loop."""
    s = (V - p) @ u
    inside = s >= 0
    newv, neww, edge_id = [], [], {}

    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in edge_id:
            t = s[a] / (s[a] - s[b])
            edge_id[k] = len(V) + len(newv)
            newv.append(V[a] + t * (V[b] - V[a]))
            neww.append((1 - t) * W[a] + t * W[b])
        return edge_id[k]

    out = [f for f in F if inside[f].all()]
    for f in F[inside[F].any(1) & ~inside[F].all(1)]:
        poly = []
        for i in range(3):
            a, b = int(f[i]), int(f[(i + 1) % 3])
            if inside[a]:
                poly.append(a)
            if inside[a] != inside[b]:
                poly.append(cut(a, b) if inside[a] else cut(b, a))
        out += [[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)]
    V2 = np.r_[V, np.array(newv).reshape(-1, 3)]
    W2 = np.r_[W, np.array(neww).reshape(-1, W.shape[1])]
    return V2, np.array(out, np.int64), W2


def _hand_rig(g: _Gen, body_xml: Path) -> dict:
    """The right-hand rig in soma_hand_rig_right.npz's format, from SMPL-X's right-hand skin, sized exactly as hand.py
    will read the generated body.xml (hand_geometry's mean of the right and mirrored-left hands), so that hand.py's
    rest skeleton reproduces it: bone_scale = 1, g = 1. Every joint frame is world-aligned (native frame), the wrist at
    the origin; bind pose = T-pose (SMPL-X's zero pose, hand flat). SMPL-X has no metacarpal (CMC) joints for the
    fingers: Index1 .. Pinky1 sit where SOMA's rig puts them relative to the wrist and the MCP (_soma_cmc_coords),
    and take the wrist's skinning weight along their metacarpal (CMC_RAMP, lateral share CMC_SIGMA), so hand.py's
    hypothenar split (little-CMC weights) works; SMPL-X's thumb1 is the thumb's CMC."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from . import hand as H
    d = H.mean_dims(H.dims_from_body_xml(body_xml, "Right"), H.dims_from_body_xml(body_xml, "Left"))
    off, tips = d["offsets"], d["tips"]
    P = np.zeros((25, 3))
    P[1] = off["Thumb1"]
    P[2] = P[1] + off["Thumb2"]
    P[3] = P[2] + off["Thumb3"]
    P[4] = P[3] + (tips["Thumb3"] - 0.0002) * _unit(P[3] - P[2])
    for f in _LONG:
        j1 = H.JOINTS.index(f + "1")
        P[j1 + 1] = off[f + "2"]
        P[j1 + 2] = P[j1 + 1] + off[f + "3"]
        P[j1 + 3] = P[j1 + 2] + off[f + "4"]
        P[j1 + 4] = P[j1 + 3] + (tips[f + "4"] - 0.0002) * _unit(P[j1 + 3] - P[j1 + 2])
    cmc = _soma_cmc_coords()
    for f in _LONG:
        j1 = H.JOINTS.index(f + "1")
        P[j1] = np.linalg.norm(P[j1 + 1]) * (cmc[f] @ _palm_coords(P, f))
    # SMPL-X's right-hand skin, cut by a plane HAND_CUT_M proximal of the wrist joint, perpendicular to the forearm
    ix = joint_index
    w, e = g.J55[ix("right_wrist")], g.J55[ix("right_elbow")]
    u = _unit(w - e)
    nm = len(g.F_skin) - len(g.loop)                              # the skin's own faces (not the mouth cap)
    Vc, Fc, Wc = _clip_plane(g.V[:g.nv], g.F_skin[:nm], g.W55[:g.nv], w - HAND_CUT_M * u, u)
    used = np.unique(Fc)
    A = coo_matrix((np.ones(Fc.size), (Fc.ravel(), np.roll(Fc, 1, 1).ravel())), shape=(len(Vc), len(Vc)))
    _, lab = connected_components(A, directed=False)
    wd = np.where(Wc[:, ix("right_wrist")] > 0.5)[0]
    comp = np.bincount(lab[np.intersect1d(wd, used)]).argmax()
    keep = np.where(lab == comp)[0]
    keep = np.intersect1d(keep, used)
    remap = -np.ones(len(Vc), np.int64)
    remap[keep] = np.arange(len(keep))
    Fh = remap[Fc[(lab[Fc] == comp).all(1)]]
    Vh, Wh55 = Vc[keep], Wc[keep]
    # skin -> rig frame: centred on the wrist, shifted by the mean offset of SMPL-X's right finger joints from the
    # rig's (the mean of both hands moves the joints relative to the right hand's skin; ~1-2 mm, the left wrist joint
    # sits differently in its hand)
    # (thumb1 left out: the rig's Thumb1 is the relocated CMC pivot, _thumb_cmc, not SMPL-X's joint)
    fj = [("thumb", k, k) for k in (2, 3)] + [(f.lower(), k, k + 1) for f in _LONG for k in (1, 2, 3)]
    delta = np.mean([(g.J55[ix(f"right_{f}{k}")] - w) - P[H.JOINTS.index(f"{'Thumb' if f == 'thumb' else f.capitalize()}{kk}")]
                     for f, k, kk in fj], axis=0)
    X = Vh - (w + delta)
    # weights: SMPL-X's right-hand joints; anything else (the forearm ring) to the wrist
    W = np.zeros((len(X), 25))
    cols = {ix("right_wrist"): 0, ix("right_thumb1"): 1, ix("right_thumb2"): 2, ix("right_thumb3"): 3}
    for f in _LONG:
        j1 = H.JOINTS.index(f + "1")
        for k in (1, 2, 3):
            cols[ix(f"right_{f.lower()}{k}")] = j1 + k
    for j, c in cols.items():
        W[:, c] = Wh55[:, j]
    W[:, 0] += 1.0 - W.sum(1)
    W = _synth_cmc(W, X, P)
    T = np.tile(np.eye(4), (25, 1, 1))
    T[:, :3, 3] = P
    closed = H.closed_skin(X, Fh)
    if not closed.is_watertight:
        raise ValueError("SMPL-X hand rig: the skin capped at the wrist is not watertight")
    return {"bind_pose_world": T, "t_pose_world": T.copy(), "bind_shape": X, "skinning_weights": W.astype(np.float32),
            "faces": Fh.astype(np.int32), "joint_parent_ids": np.array(H.PARENT, np.int64),
            "joint_names": np.array(H.JOINTS), "delta_m": delta, "cut_m": HAND_CUT_M,
            "hand_volume_m3": float(closed.volume)}


CMC_RAMP = (-0.3, 0.2)       # along CMC -> MCP (0 at the CMC, 1 at the MCP): the wrist's weight passes to the metacarpal
                             # from t = -0.3 to 0.2 (smoothstep), as in SOMA's rig (wrist weight ~0.8 at t = -0.3,
                             # ~0.2 at 0, ~0 at 0.2)
CMC_SIGMA = 0.008            # m: lateral spread of each metacarpal's share (rays ~10 mm apart)


def _synth_cmc(W: np.ndarray, X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Metacarpal (Index1 .. Pinky1) weights synthesized from the wrist's: each vertex's wrist weight passes to the
    metacarpals by ramp(t_f) x share_f, t_f its position along metacarpal f (CMC -> MCP), share_f a Gaussian of its
    distance across the palm from that metacarpal, normalised over the four."""
    from . import hand as H
    W = W.copy()
    n = H.palm_normal(P)
    sh, rp = [], []
    for f in _LONG:
        j1 = H.JOINTS.index(f + "1")
        a, b = P[j1], P[j1 + 1]
        seg = b - a
        t = ((X - a) @ seg) / (seg @ seg)
        r = (X - a) - np.outer(t, seg)
        r -= np.outer(r @ n, n)                                   # across the palm only (not palmar / dorsal depth)
        sh.append(np.exp(-0.5 * (np.linalg.norm(r, axis=1) / CMC_SIGMA) ** 2))
        x = np.clip((t - CMC_RAMP[0]) / (CMC_RAMP[1] - CMC_RAMP[0]), 0.0, 1.0)
        rp.append(x * x * (3 - 2 * x))
    sh = np.array(sh)
    sh /= np.maximum(sh.sum(0), 1e-300)
    w0 = W[:, 0].copy()
    for k, f in enumerate(_LONG):
        j1 = H.JOINTS.index(f + "1")
        W[:, j1] = w0 * rp[k] * sh[k]
    W[:, 0] = w0 - sum(W[:, H.JOINTS.index(f + "1")] for f in _LONG)
    return W


# =================================================================================================================
# build / ensure
# =================================================================================================================
def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _write_npz(path: Path, **arrays) -> None:
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _body_xml_links(path: Path) -> tuple[dict, dict]:
    """(link -> world origin at qpos0, link -> [(geom name, world vertices or None)]) of a body.xml (frames
    world-aligned at qpos0), as the SOMA-X skin export reads them."""
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    meshes = {mm.get("name"): np.array(mm.get("vertex").split(), float).reshape(-1, 3)
              for mm in root.find("asset").findall("mesh")}
    pos, geoms = {}, {}

    def walk(b, p):
        q = p + np.array(b.get("pos", "0 0 0").split(), float)
        assert b.get("quat") is None
        pos[b.get("name")] = q
        geoms[b.get("name")] = [(gg.get("name"), q + meshes[gg.get("mesh")] if gg.get("mesh") else None)
                                for gg in b.findall("geom")]
        for c in b.findall("body"):
            walk(c, q)

    walk(root.find("worldbody/body"), np.zeros(3))
    return pos, geoms


def build(sid: str = "neutral", gender: str | None = None, betas=None) -> dict:
    """Generate (overwrite) every file of SMPL-X subject `sid`; returns a report (masses, measurements, checks)."""
    return _build(sid, gender, betas, geometry=True)


def _geometry_part(xml: str) -> str:
    """body.xml without its <inertial> elements: what the hand rig, the skin's checks and every collider fit see."""
    import re
    return re.sub(r"<inertial [^>]*/>", "", xml)


def build_body(sid: str = "neutral", gender: str | None = None, betas=None) -> dict:
    """Regenerate body.xml and subject.json only (a GENERATOR_VERSION bump with the geometry unchanged: masses,
    inertia): the skin, topology and hand rig stay as they are, and so do the caches derived from them (capsule fits:
    10-20 min). If body.xml's geometry does not come out identical (a geometry change without a GEOMETRY_VERSION bump),
    everything is rebuilt instead."""
    return _build(sid, gender, betas, geometry=False)


def _build(sid: str, gender: str | None, betas, geometry: bool) -> dict:
    import time
    import warnings
    from scipy.spatial import cKDTree
    t0 = time.perf_counter()
    gender = gender_of(sid, gender)
    key = model_key(gender, betas)
    ks = _key_str(key)
    g = _Gen(sid, gender, betas)
    xml, info = _body_xml(g)
    d = subject_dir(sid)
    d.mkdir(parents=True, exist_ok=True)
    SKIN_DIR.mkdir(parents=True, exist_ok=True)
    if not geometry:
        try:
            old = (d / "body.xml").read_text()
        except OSError:
            old = None
        if old is None or _geometry_part(old) != _geometry_part(xml) or _stored_key(sid) != ks:
            warnings.warn(f"SMPL-X {sid}: body.xml's geometry changed without a GEOMETRY_VERSION bump (or files are "
                          f"missing): rebuilding every output")
            geometry = True
    _write_text(d / "body.xml", xml)
    # ---- checks against body.xml (as the SOMA-X skin export) -----------------------------------------------------
    pos, geoms = _body_xml_links(d / "body.xml")
    jerr = {n: float(np.linalg.norm(p - g.pos[n])) for n, p in pos.items()}
    smplx_err = max(float(np.linalg.norm(pos[LINK[j]] - g.J55[i])) for i, j in enumerate(JOINT_NAMES)
                    if LINK[j] in pos)
    tree = cKDTree(g.V[g.owner != ""])
    herr = {}
    for link, gl in geoms.items():
        for gname, Xg in gl:
            if Xg is None or link.endswith("Leg") or gname == "Hips_1":
                continue
            herr[gname] = float(tree.query(Xg)[0].max())
    stature = float(np.ptp(g.V[g.owner != ""][:, 2]))
    checks = {"check_joint_max_err_m": max(jerr.values()), "check_joint_worst": max(jerr, key=jerr.get),
              "check_smplx_joint_max_err_m": smplx_err,
              "check_hull_vertex_max_err_m": max(herr.values()), "check_hull_worst": max(herr, key=herr.get)}
    rig, meta = None, {}
    if geometry:      # the geometry outputs (build_body leaves them, and the caches derived from them, alone)
        # ---- hand rig ---------------------------------------------------------------------------------------------------
        rig = _hand_rig(g, d / "body.xml")
        _write_npz(rig_file(sid), key=np.array(ks), meta=np.array(json.dumps({**key, "subject": _subject(sid)})), **rig)
        # ---- skin + topology (colliders.py) -----------------------------------------------------------------------------
        seated_ids = np.where(np.isin(g.owner, SEATED_OWNERS))[0].astype(np.int32)
        seated = np.stack([(g.seated_cache.get(dg) if dg in g.seated_cache else g.seated(dg))[seated_ids]
                           for dg in SKIN_SEATED_DEG])
        Vad, Jad, Rad = g.armsdown()
        pred = g.P59.copy()                                   # the posed joints vs the rigid chain of the rotations
        depth = np.zeros(len(TOPO_NAMES), int)
        for j in range(len(TOPO_NAMES)):
            p = j
            while g.parents59[p] >= 0 and p != 0:
                p = g.parents59[p]
                depth[j] += 1
        for j in np.argsort(depth, kind="stable"):
            p = g.parents59[j]
            if p >= 0 and j != 0:
                pred[j] = pred[p] + Rad[p] @ (g.P59[j] - g.P59[p])
        # the thumb CMC (thumb1) is the relocated pivot (_thumb_cmc), not SMPL-X's joint: compare it separately
        chain_err = np.abs(pred - Jad)
        th1 = [joint_index(f"{s_}_thumb1") for s_ in ("left", "right")]
        thumb1_err = float(chain_err[th1].max())
        chain_err[th1] = 0.0
        meta = {"subject": _subject(sid), "seated_deg": list(SKIN_SEATED_DEG),
                "frame": "body.xml native (z up, faces -y, left +x, feet on z=0), metres", "model": "SMPL-X v1.1",
                "key": ks, **key,
                **checks,
                "stature_m": stature,
                    "body_xml_geometry_sha1": hashlib.sha1(_geometry_part(xml).encode()).hexdigest()[:10],
                "armsdown": {"degrees": SMPLX_ARMS_DOWN_DEG, "check_chain_max_err_m": float(chain_err.max()),
                             "thumb1_pivot_offset_m": thumb1_err,     # the relocated CMC vs SMPL-X's thumb1 (expected)
                             "correctives": f"SMPL-X pose blend shapes x clip({CORR_GAIN} x arm-chain weight share, 0, 1)",
                             "pose": "drink_water's seated start on smplx/v1_1/neutral (SMPLX_ARMS_DOWN_DEG)",
                             "flank_depth_mm": {S: round(1000 * g.arm_flank_depth(Vad, S), 2) for S in ("Right", "Left")}},
                "seated_correctives": "SMPL-X pose blend shapes (posedirs) on"}
        _write_npz(skin_file(sid), verts=g.V.astype(np.float32), joints=g.P59.astype(np.float32),
                   seated=seated.astype(np.float32), meta=np.array(json.dumps(meta)),
                   armsdown_delta=(Vad - g.V).astype(np.float32), armsdown_joints=Jad.astype(np.float32),
                   armsdown_R=Rad.astype(np.float32))
        order = np.argsort(-g.W59, axis=1)[:, :8]
        w_val = np.take_along_axis(g.W59, order, axis=1)
        w_idx = np.where(w_val > 0, order, 0)
        _write_npz(topology_file(sid), faces=g.F_all.astype(np.int32), faces_low=g.F_all.astype(np.int32),
                   lod_mid_to_low=np.arange(len(g.V), dtype=np.int32), joint_names=np.array(TOPO_NAMES),
                   parents=g.parents59.astype(np.int16), w_idx=w_idx.astype(np.uint8), w_val=w_val.astype(np.float32),
                   dominant=g.dominant.astype(np.uint8), inner=g.inner, seated_ids=seated_ids,
                   seated_deg=np.asarray(SKIN_SEATED_DEG, np.float32),
                   meta=np.array(json.dumps({"source": "SMPL-X v1.1 (MPI-IS; not redistributable), generated by "
                                             "hoigenbench.sim.smplx_body", "key": ks, **key,
                                             "faces": "skin (mouth capped by a fan to the extra last vertex) + eyeballs; "
                                                      "faces_low = faces (no decimation)"})))
    # ---- subject.json (last: it carries the key ensure() checks first) ---------------------------------------------
    hl = {S: hand_length(g, S) for S in ("Right", "Left")}
    hb = {S: hand_breadth(g, S) for S in ("Right", "Left")}
    pop = {S: popliteal_height(g.V, g.owner, g.pos[f"{S}Shin"], S) for S in ("Right", "Left")}
    mass = info["mass_kg"]
    wb = info["whole_body"]
    ach = {"stature_cm": round(100 * stature, 3), "shape_mass_kg": round(wb["mass_kg"], 3),
           "model_mass_kg": round(mass, 3), "density_kg_m3": round(mass / info["volume_m3"], 3),
           "hand_length_cm": round(50 * (hl["Right"] + hl["Left"]), 3),
           "hand_breadth_cm": round(50 * (hb["Right"] + hb["Left"]), 3),
           "humerus_cm": round(50 * sum(np.linalg.norm(g.pos[f"{S}ForeArm"] - g.pos[f"{S}Arm"]) for S in ("Right", "Left")), 3),
           "femur_cm": round(50 * sum(np.linalg.norm(g.pos[f"{S}Shin"] - g.pos[f"{S}Leg"]) for S in ("Right", "Left")), 3),
           "popliteal_height_cm": round(50 * (pop["Right"] + pop["Left"]), 3),
           "knee_height_cm": round(50 * (g.pos["RightShin"][2] + g.pos["LeftShin"][2]), 3),
           "per_side": {S: {"hand_length_cm": round(100 * hl[S], 3), "hand_breadth_cm": round(100 * hb[S], 3),
                            "popliteal_height_cm": round(100 * pop[S], 3)} for S in ("Right", "Left")}}
    js = {"subject_id": sid,
          "smplx": {"model": "SMPL-X", "version": "1.1", "file": model_file(gender).name,
                    "url": DOWNLOAD_URL, "licence": "SMPL-X Model License (MPI-IS): non-commercial, no redistribution; "
                    "this file is derived from it and stays local (gitignored)",
                    "gender": gender, "betas": key["betas"], "expression": "zeros", "pose": "zero pose (T-pose, flat hands)",
                    "model_sha1": key["model_sha1"], "generator": "hoigenbench.sim.smplx_body",
                    "generator_version": GENERATOR_VERSION, "geometry_version": GEOMETRY_VERSION, "key": ks,
                    "frame": "native: z up, faces -y, left +x, pelvis joint at x = y = 0, lowest skin on z = 0"},
          "targets": {"sex": SEX[gender], "age": AGE, "height_cm": ach["stature_cm"], "weight_kg": ach["model_mass_kg"],
                      "bmi": round(mass / stature ** 2, 3), "hand_length_cm": ach["hand_length_cm"],
                      "hand_breadth_cm": ach["hand_breadth_cm"],
                      "note": "the stock SMPL-X body at betas 0 (a healthy adult, no impairment): targets = achieved; "
                              "sex null = both sexes (neutral model), age: a healthy young adult (joint_limits)"},
          "achieved": ach,
          "rest_pose": {"note": "qpos0 = SMPL-X with mirror-averaged joints (symmetrize_joints; joint_shift_mm: each "
                                "joint's shift, native frame) straightened into a T-pose (smplx_body.straighten; legs "
                                "abducted leg_abduction_deg): per joint, the local rotation (native frame, deg) from "
                                "SMPL-X's zero pose; joint_refs: body.py's hinge values at this pose (anatomical "
                                "angles); then the remaining bone angles and the left / right asymmetry",
                        "symmetrized": True,
                        "joint_shift_mm": {j: np.round(1000 * g.joint_shift[i], 3).tolist()
                                           for i, j in enumerate(JOINT_NAMES) if np.linalg.norm(g.joint_shift[i]) > 1e-7},
                        "leg_abduction_deg": LEG_ABDUCTION_DEG, "joint_refs": JOINT_REFS,
                        "straightening": g.straight_info, "after": _rest_kinks(g), "asymmetry": _asymmetry(g)},
          "inertia": {"method": "closed skin (mouth capped) filled with a grid (4 mm; 1.5 mm distal of the wrists); "
                                "each cell to a link: joint planes bound the limbs, trunk, neck and head "
                                "(smplx_body.PLANE_LINKS), between them the link of the nearest skin vertex (SMPL-X's "
                                "dominant joint) that may own it, mirror-symmetric (cell_owner_mirrored); regional "
                                "densities: Dempster 1955 (Winter table 4.1) scaled to the whole-body mass "
                                "(whole_body_mass: Deurenberg 1991 body fat at the body's BMI -> Siri 1961 tissue "
                                "density, lungs' air at FRC, ECCS 1993)",
                      "n_cells": info["n_cells"], "n_cells_bone_fallback": info["n_cells_bone_fallback"],
                      "density_kg_m3": round(mass / info["volume_m3"], 3), "volume_m3": round(info["volume_m3"], 6),
                      "whole_body": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in wb.items()},
                      "dempster_density_kg_m3": DEMPSTER_DENSITY, "density_scale": round(info["density_scale"], 6),
                      "dempster_mass_kg": round(info["dempster_mass_kg"], 3),
                      "region_density_kg_m3": {r: round(v, 2) for r, v in info["region_density"].items()},
                      "link_region": {l: _region(l) for l in LINKS},
                      "segment_volume_l": {k: round(1000 * v, 5) for k, v in info["segment_volume_m3"].items()},
                      "segment_mass_kg": {k: round(v, 5) for k, v in info["masses"].items()}},
          "body_xml": {"excludes": [list(p) for p in info["excludes"]],
                       "left_right_rest_overlaps_mm": info["left_right_rest_overlaps_mm"]}}
    _write_text(d / "subject.json", json.dumps(js, indent=2))
    if geometry:
        _drop_derived(sid)
    _clear_caches()
    _VERIFIED.pop(sid, None)
    out = {"subject": _subject(sid), "seconds": round(time.perf_counter() - t0, 2), "key": ks,
           "geometry_rebuilt": geometry, "mass_kg": mass, "stature_m": stature, "checks": checks, "achieved": ach,
           "rest_pose": js["rest_pose"], "excludes": info["excludes"],
           "left_right_rest_overlaps_mm": info["left_right_rest_overlaps_mm"], "masses": info["masses"],
           "whole_body": wb}
    if geometry:
        out["armsdown_chain_err_m"] = meta["armsdown"]["check_chain_max_err_m"]
        out["rig"] = {"n_verts": int(len(rig["bind_shape"])), "delta_mm": (1000 * rig["delta_m"]).round(3).tolist(),
                      "hand_volume_m3": rig["hand_volume_m3"]}
    return out


def _subject(sid: str) -> dict:
    return {"set": SET, "version": VERSION, "id": sid}


def _drop_derived(sid: str) -> list[str]:
    """Delete the caches derived from subject `sid`'s previous files (capsule colliders, hand capsules and hull
    template, selfcol chest proxy; their names carry the subject's stem): a rebuild makes them stale."""
    from .hand import HAND_DATA
    st = stem(sid)
    gone = []
    for folder, pats in ((SKIN_DIR, (f"capsules_{st}_*.json", f"hand_capsules_{st}_*.json",
                                     f"selfcol_chest_{st}_*.json", f"trunk_*_{st}_*.json")),
                         (HAND_DATA, (f"hull_template_{st}_*.json",))):
        for pat in pats:
            for p in folder.glob(pat):
                p.unlink(missing_ok=True)
                gone.append(p.name)
    return gone


def _clear_caches() -> None:
    """Drop in-process caches of files a (re)build replaced."""
    from . import colliders as C
    from . import hand as H
    for f in (C.topology, C._skin, C._fit_owner_cached, C._body_capsules_world, C._trunk_pieces_cached, H.rig,
              H._geometry_cached):
        f.cache_clear()


def _stored_key(sid: str) -> str | None:
    """The key every output of `sid` carries, or None if one is missing or they disagree."""
    try:
        js = json.loads((subject_dir(sid) / "body.xml").with_name("subject.json").read_text())
        k = js["smplx"]["key"]
        if not (subject_dir(sid) / "body.xml").exists():
            return None
        for p in (skin_file(sid), topology_file(sid)):
            with np.load(p, allow_pickle=False) as z:
                if json.loads(str(z["meta"])).get("key") != k:
                    return None
        with np.load(rig_file(sid), allow_pickle=False) as z:
            if str(z["key"]) != k:
                return None
        return k
    except (OSError, KeyError, ValueError):
        return None


def _stored_generator(sid: str) -> int | None:
    try:
        return int(json.loads((subject_dir(sid) / "subject.json").read_text())["smplx"]["generator_version"])
    except (OSError, KeyError, ValueError):
        return None


@contextmanager
def _lock():
    PEOPLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(PEOPLE_DIR / ".build.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


_VERIFIED: dict[str, str] = {}      # subject ids checked in this process


def is_smplx(subject: dict | None) -> bool:
    return bool(subject) and subject.get("set") == SET


def ensure(subject: dict) -> Path:
    """The folder of SMPL-X subject `subject` ({"set": "smplx", "version": "v1_1", "id": ...}), its files built if
    missing or stale: every output if the geometry key (model sha1, gender, betas, GEOMETRY_VERSION) differs, body.xml
    and subject.json only (build_body) if just GENERATOR_VERSION does. Without the model files, existing outputs of
    this GENERATOR_VERSION are used as they are."""
    if subject.get("version", VERSION) != VERSION:
        raise ValueError(f"SMPL-X subjects are version {VERSION!r}, not {subject.get('version')!r}")
    sid = str(subject["id"])
    if sid in _VERIFIED:
        return subject_dir(sid)
    gender = gender_of(sid, subject.get("gender"))
    if model_file(gender).exists():
        ks = _key_str(model_key(gender, subject.get("betas")))
        if _stored_key(sid) != ks:
            with _lock():
                if _stored_key(sid) != ks:
                    build(sid, gender, subject.get("betas"))
        elif _stored_generator(sid) != GENERATOR_VERSION:          # geometry current, masses not: body.xml + json
            with _lock():
                if _stored_generator(sid) != GENERATOR_VERSION:
                    build_body(sid, gender, subject.get("betas"))
        _VERIFIED[sid] = ks
    else:
        if _stored_generator(sid) != GENERATOR_VERSION or not all(p.exists() for p in outputs(sid)):
            raise FileNotFoundError(_missing_msg(gender) + f" (needed to generate SMPL-X subject {sid!r}; generated "
                                    f"files of generator version {GENERATOR_VERSION} would be used as they are)")
        _VERIFIED[sid] = "unverified"
    return subject_dir(sid)


def status() -> dict:
    out = {"model_dir": str(model_dir()), "models": {g: model_file(g).exists() for g in GENDERS}, "subjects": {}}
    for sid in GENDERS:
        out["subjects"][sid] = {"built": all(p.exists() for p in outputs(sid)), "generator": _stored_generator(sid)}
    return out
