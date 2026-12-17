# Vendored subjects (SOMA-X rigid bodies)

hoigenbench reads its simulated people from here. `hoigenbench.assets.data_root()` returns `hoigenbench/assets`
(the folder holding `people/`).

## What is here

| path | subjects | notes |
|---|---|---|
| `clinicians/v2/c000` .. `c019` | 20 | adults, ages 25-64; `c000` is drink_water version 1's subject |

This version is built with seated colliders (the earlier v1 lacks them).

Not vendored: `smplx/v1_1/<id>/` (`neutral`, `male`, `female`), SMPL-X bodies that `hoigenbench.sim.smplx_body`
generates locally from the user's SMPL-X model files (`hgb smplx install`, `hgb smplx build`). SMPL-X's licence
forbids redistribution, so that folder is gitignored and not in `SHA256SUMS`.
Each subject folder holds:

* `body.xml`: the MuJoCo MJCF rigid body (links, inertia, joints, colliders as inline meshes / capsules; no
  external files). `hoigenbench.sim.body.load_body` reads it.
* `subject.json`: sampled targets, the SOMA-X / Anny parameters, achieved measurements (stature, mass, hand
  size; `hoigenbench.sim.hand` reads the hand sizes) and the appearance choices.
* `identity.npz`: the SOMA-X identity (Anny phenotype coefficients, scale parameters, joint orientations).

At the version level, `spec.yaml` (population spec) and `manifest.json` (build records: command,
software versions, data sources) are kept for provenance; no code reads them. `SHA256SUMS` lists every vendored
data file. Not vendored: the dressed `.glb` / `.usda` meshes and their textures (render-only, about 1 GB).

## Provenance

* Generated on 2026-11-02 with an internal tool from SOMA-X and Anny (20 subjects, seed 0; the build command and
  versions are in `manifest.json`), and copied here byte for byte on 2026-11-12 (the hashes in `SHA256SUMS` were
  checked against the source).
* Body model: py-soma-x 0.1.0 (NVIDIA SOMA-X, https://github.com/NVlabs/SOMA-X) with SOMA-X assets revision
  `6db1b4e8d737db240e680ca5358ae2897f2d9427` (https://huggingface.co/nvidia/SOMA-X), identity model Anny 0.6.1
  (NAVER Corporation; 11 phenotype coefficients). Also MuJoCo 3.14.0, numpy 2.5.3, scipy 1.18.1,
  torch 2.14.1+cpu (`manifest.json`, `bodies.software`).
* Statures, masses and ages are sampled from published population statistics (GBD 2021, WPP 2024, NCD-RisC,
  ANSUR II, NHANES anthropometry, ...); segment inertia follows de Leva (1996). The full list is in each
  `manifest.json` under `bodies.sources`.

## Licences

* SOMA-X (NVIDIA Corporation): Apache License 2.0. Text in `../LICENSES/SOMA-X-LICENSE` (from py-soma-x
  0.1.0; the same text ships with the SOMA-X assets).
* Anny (NAVER Corporation, 2025): code under Apache License 2.0, text in `../LICENSES/Anny-LICENSE` (from
  anny-0.6.1's dist-info). Anny's README adds that its body-model data (MakeHuman assets adapted from MPFB2,
  `data/mpfb2`) are CC0 1.0 and its "soma" topology is adapted from SOMA-X (Apache-2.0). Anny's optional
  SMPL-X topology is non-commercial and is not used here (`identity_model_type` is `anny` for every subject).
* The tool that built the files: Apache License 2.0.

The files here are derived from the works above and are redistributed under their terms. Keep this README,
`../LICENSES/` and the repository's `NOTICE` with them.

## Updating

Copy the new subject folders (`body.xml`, `subject.json`, `identity.npz` only), regenerate `SHA256SUMS`
(`cd hoigenbench/assets/people && sha256sum clinicians/*/*/* clinicians/*/manifest.json clinicians/*/spec.yaml > SHA256SUMS`) and update
the provenance above. A changed `body.xml` changes the compiled model, and with it every past score of the tasks that use
that subject.
