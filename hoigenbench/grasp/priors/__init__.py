"""Human grasp priors: from dataset hand poses to hand v3 joint targets and planner seeds.

Code only. The repository ships NO dataset values and no MANO / SMPL-X model data: every hand-pose dataset
considered is non-commercial or unclear for redistribution, so nothing derived from them
(per-sample or aggregate) enters the repository. Derived files are written locally (results/ is gitignored) and
passed to code by path.

    keypoints   the 21-keypoint layout shared by MANO / SMPL-X / DexYCB / OakInk and this body's hand v3
    mano        a numpy MANO layer that loads the USER'S model file ($HGB_MANO_DIR); joints + mesh
    retarget    HandRetargeter: 21 keypoints -> hand v3 joint angles and actuator targets (bone-direction IK on the
                private hand model, v3 ranges, coupled limits, thumb comfort margin)
    power_prior pilot family: the power family's planner seeded by a local prior file (tilt, thumb azimuth / height)
"""
