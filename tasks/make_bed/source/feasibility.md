# make_bed: feasibility (status pending_physics)

## 1. Missing capabilities

1. **Walking.** A queen mattress is 1.52 x 2.03 m; pulling the comforter's top edge from the foot to the head and
   evening it from both sides needs the person to walk along the bed and round it. From a static stance at the foot
   the hands reach ~0.5 m onto the bed (reach sphere, mattress top 0.60 m: class B-C for the
   near half only). No gait exists in the body (the standing stance is static).
2. **Cloth.** The comforter (2.29 x 2.29 m, 1.8 kg; queen comforter sizes V-cit) as a MuJoCo 4 flex sheet; its
   coverage, flatness and overhangs are computed from its vertices by the planned cloth builder (extras listed in the
   bed's constants). Cloth grasp and stroke skills are a new family.

## 2. What builds today

The queen_bed (static, the mattress its own entity, stiff contact: a mattress's give is not modelled) and the rigid pillow
(catalog.d/A6.yaml pillow_rigid); the standing body at the foot. hgb taskcheck: builds, audit clean. Found at the rest
check: the pillow sank 4 mm into the first version's soft mattress contact (now the props' stiff contact), and its first
start overlapped the headboard (it slid 11 cm; moved 8 cm toward the foot).

## 3. Items no body has passed yet

All; the task cannot be attempted until walking and cloth exist. The pillow placement (X3) is the only part testable
on today's physics, and only from the bed's near side.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3, in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Screen: the walking posture has no gait, which is not a cloth problem. Cloth cost: a flat 2.29 x 2.29 m comforter at a 5 cm mesh (screen rig, fold=none) costs 310 ms/step while draping (2,209 vertices; ~1.7 h CPU per 40 s episode).
- **Result: FAIL (blocked), stays pending_physics.**
