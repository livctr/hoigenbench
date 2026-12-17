# close_umbrella feasibility (2026-11-15; pending_physics)

## 1. Reach (seated, taskcheck)

Seven declared contacts (source/reach.yaml): take the handle on the table, hold it upright beside the table, the
runner at its open and closed stops, the wrap round the bundle, the snap, and laying the umbrella down. Classes in the
taskcheck output. The open canopy (0.95 m across) held upright beside the table reaches over the person's right
shoulder: whether it clears the head and the table is a question for the planned builder's settled pose (not checked).

## 2. What builds today (MuJoCo 4.0.1)

- Table, chair: drink_water's. Nothing else: the umbrella is planned as one object.

## 3. Planned physics and the gap

- **Rigid linkage (buildable, not built)**: shaft + handle (free body, ~0.2 kg), runner on a slide joint along the
  shaft (travel 0.25 m, frictionloss), 8 ribs hinged at the top notch and 8 stretchers hinged at the runner, each
  rib-stretcher loop closed by an object-internal connect (audit.py allows object-internal equalities: "object-internal
  mechanism"). The top catch that holds the runner open is a spring catch (a detent: a new mechanism law, or a
  passive leaf spring of contact geoms).
- **Canopy (the gap)**: an octagonal cloth_graded disc (~0.95 m across, ~0.12 kg) sewn to the 8 rib tips and the top
  notch. Sewing cloth vertices to moving rigid rib tips needs flex-vertex-to-body attachment inside one object (flex
  pins on the ribs) and the loose folds must wind round the shaft under the hand; no builder, no rig. Cost next to the
  body unknown (cloth_graded 389 vertices: 19-30 ms/step next to the body).
- **Strap and snap (the gap)**: a 20 x 2 cm cloth band sewn to one panel's hem with a snap fastener whose halves engage
  under a press (~15 N, estimate) and hold until pulled apart: a detent law between two strap vertices (a new
  force-applying mechanism; a breakaway law would be the candidate).
- What a policy needs from the physics: the runner slides under a ~10 N pull past the catch; the ribs fold as the
  runner moves (linkage); the canopy collapses with the ribs and can be wound tight by a hand; the strap wraps and the
  snap engages and holds.

## 4. Items no body has passed yet

All of them (pending_physics): every event needs the planned umbrella.

## 5. Scoping (2026-11-26): NOT attempted, stays L0

Nothing was simulated for this task in this scoping, so nothing here is measured. The gap is the build, not one blocker:
there is no `a19_umbrella` builder (grep finds no umbrella object in hoigenbench/sim/objects), so no success-gating
interaction (E2-E7) can be rigged. To get to L1, all of these have to be built:
1. The rigid linkage: shaft + handle as a free body, the runner on a slide with a top catch, 8 ribs and 8 stretchers,
   loops closed by object-internal connects. Allowed by audit.py; about one builder module.
2. The canopy: a flexcomp disc (dof full) whose rib-tip vertex bodies are tied to the ribs by object-internal connects,
   and the centre pinned to the shaft. The wrap item (95 % of the canopy within 6 cm of the shaft) needs a rig of
   hand stand-ins winding the collapsed folds. This is the hardest and least certain part.
3. The strap and fastener. The planned snap is a detent law between strap vertices, which is a new force-applying
   mechanism and needs its own decision (button / zip joins were reserved). A scene-variant route:
   a hook-and-loop strap (sold on retail umbrellas) held by constant, sourced adhesion, the allowed
   material-property class (fridge_note's strip adhesion is the precedent). X5 still reads the fastener halves'
   distance (<= 4 mm) after a press, so the rubric would not change. This needs a source and a documented change. NOT filed.
Still open (inferred, not checked): whether the open 0.95 m canopy, held upright beside the table, clears the head
and the table (section 1).

## 6. v2 (2026-12-10): built, body reference E1-E3 (measured)

The umbrella is built (hoigenbench/sim/objects/a19_umbrella.py; source/choices.md): rigid linkage, catch detent,
rigid-gore canopy stand-in, link-chain strap, contact-driven snap. Measured: standalone, the catch releases at 8.0 N and the
linkage collapses to 2.7 deg with loop error < 0.1 mm; on the body (reference/close_umbrella, 34.10) the handle pick,
the catch release and the collapse to 12-13 deg fire (E1-E3). Not measured: the gores laid by a hand (E4), the strap wrap (E5),
the snap under a press (E6: SnapHook never engaged by a hand or a rig), the set-down (E7). Sections 1-5 above describe v1's
plan; source/reach.yaml still holds v1's planned contacts.
