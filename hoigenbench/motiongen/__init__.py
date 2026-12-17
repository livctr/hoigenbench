"""motiongen: batched search of grasp parameters on the GPU, verified on the CPU bench.

Prototype. Modules:
- handrig: the v3 hand on an actuated forearm base, the table and the object, cut from a bench scene.
- hooks: the bench's per-step physics hooks in batched form (dynamic pads, torque caps, passive limits).
- prior: the family's own plan, exported from the bench start.
- controller: a vectorised emulation of the power family's approach, closure and hold, and the bench's lift, hold
  and shake.
- rollout: CPU MuJoCo and MuJoCo Warp backends, with the hooks as Warp kernels (also the full body's root gravcomp).
- search: evaluate and CEM on the rig.
- verify: candidates on the CPU bench, held-out seeds.
- benchcem: CEM directly on the CPU bench.
Nothing here is used by the bench, a task, or the model under test (dev tooling). Candidates are verified with the
family's own planner, as `hgb grasptest --family <family> --tune ...` would run them.
"""
