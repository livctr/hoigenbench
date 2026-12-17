# hair_dryer (ADL-039): feasibility

2026-11-15. Rig outputs (authoring rigs): plug_rig.json, cord_probe.json, wrap_collide.json, scene_rig.json.
Reach: the taskcheck output.

## 1. Reach (seated SMPL-X neutral, body v3; source/reach.yaml)

| contact | hand | class | note |
|---|---|---|---|
| plug_pinch_R: thumb and index on the plug body from above-front, (0.34, 0.345, 0.84) | R | B | from the side also B; the left hand C (not required) |
| grip_pick_R: the grip lying on the table, from above | R | A | |
| wrap circle at z 0.98 (the dryer held up with its grip along x at (0.12, 0.20, 0.98)): top / front / back / bottom | R | see taskcheck | bottom palm-up fingers-forward A |
| wrap circle at z 0.92: top A, front B, back B, bottom D | R | not required | the bottom of a lower circle needs the forearm supinated under the dryer: hold the dryer higher, or wind by turning the dryer (text.md reading 2 allows both) |
| bar_closed_L / bar_open_L (drawer out 0.28 m) | L | A / A | the right hand on the closed bar B |
| place_grip_R / _L: the dryer lowered into the open drawer by its grip | R / L | A / A | |

The drawer unit is take_out_sweater's fixture mirrored to the left of the midline (its contacts were A / A / B
there). The receptacle box was placed after a first check: slots 10 cm above the table, 0.34 m right of the midline and
0.35 m in, facing the person.

## 2. Mechanism rigs

**Plug retention (contact only, 2026-11-15).** NEMA 1-15 blades between a fixed slot
wall and a spring-loaded leaf (slide joint, k 4000 N/m, preload 28 N, mu 0.3 brass on brass [E]). No hook, weld or
breakaway law. The stand-alone rig (plug_rig.json): withdrawal = 0.53 x preload, so 28 N gives 15.2-15.6 N; the plug
comes fully out within 0.2-0.5 N of breakaway and holds a 5 N side push. IN THE TASK SCENE (scene_rig.json, the body
present and idle, the scene's solver; a test-device force ramp on the plug body along the receptacle axis):

| ramp | breakaway (2 mm) | exit (blades clear the face, 15.4 mm) | rest drift before |
|---|---|---|---|
| 5 N/s | 15.32 N | 15.61 N | 0.005 mm |
| 20 N/s | 15.76 N | 16.40 N | 0.005 mm |

The withdrawal sits at the low end of the real range: UL 498 asks >= ~13 N (3 lbf) of a test plug [U]; new receptacles
15-45 N [U].

Numerical note: the leaf has armature 0.05 kg and damping 20 N s/m [chosen]. With the stand-alone rig's 2 g leaf (4 ms period, 2 time
steps) the scene's solver (CG, 100 iterations, not converged with the body) let the leaves fly off the blades in the
first step and the plug fell out during the settle. The static preload, and so the withdrawal force, does not depend on
the armature.

**The cord.** A 1D flexcomp limp string (inextensible edges, no bending stiffness), 0.55 m, 56 vertices at 10 mm, 30 g,
radius 3.5 mm, friction 0.6 [E], self-collision off. Vertex 0 is pinned in the dryer body at the grip's butt; the last
vertex is joined to the plug by an equality connect named dryer_cordplug. The audit classifies both the connect and the
flex's edge constraints as object-internal (audit OK; counts equality:allowed 2, flex:allowed 1). Nothing ties the plug
or the cord to the receptacle, the table or the body.
- Wrapping is possible: the cord collides with its own dryer's grip. A helix wound 2.5 turns on the grip stays draped
  (r_min 18.7 mm against the 19.5 mm contact radius), both with the pinned root and with a root joined by a connect
  (wrap_collide.json). A 10 mm segment sags < 1 mm on the 32 mm grip; 20 mm segments would cut into it.
- **MODEL LIMIT: the cord stretches unrealistically under tension.** The vertices are light
  (0.5 g), and an edge equality is soft in proportion to their mass. The cord probe: 0.7 / 34 / 197 mm of stretch at
  1 / 5 / 15 N pulled through the cord. In the task scene, a ramp on a cord vertex 0.15 m behind the plug moved the
  plug out at 5.8 N and freed it at 8.1 N, while the cord's edges stretched 1.28 m in total (scene_rig.json pull_cord).
  The cord pulls the plug off-axis (it hangs from the plug's back face), which tilts the blades out at about half the
  axial force. So a pull by the cord is easier here than a correct pull, and it is a real-world fault. The rubric never
  lets it complete the unplugging (E2) and scores it 0 in C1 (text.md reading 1).

**Stowing (scene_rig.json stow).** The rig variant of the builder starts the cord wound N turns round the grip with the
plug free. Test devices carry the dryer (6D PD force) over the open drawer (0.28 m), lower it onto the floor at
(-0.18, 0.17) and let go. They then lift the plug over the box wall and lay it beside the barrel, and push the drawer
shut with 8 N.

| wound | turns read: held / after the carry / after the tuck and close | drawer q at the end | cord vertices, plug inside |
|---|---|---|---|
| 2.5 | 2.43 / 2.09 / 1.30 | 0.000 m | 56 / 56, yes |
| 4.0 | 2.80 / 2.64 / 2.21 | 0.000 m | 56 / 56, yes |

Without the tuck, the hanging plug lies over the box's side wall. Then the drawer stopped 3.8-4.9 cm short in 3 of 3
runs (jammed). So the text asks for the plug inside, and E7 checks it. The turns read lower than wound because the
rubric counts only vertices within 45 mm of the grip axis and within its length. The 2-turn E4 threshold and the
1-turn end threshold come from these numbers (rubric.md section 5).

**Drawer.** The desktop drawer fixture (6 N to start; Jain et al. 2010): unchanged; as utensils_in_drawer / take_out_sweater.

## 3. Physics notes and items no body has passed yet
- No body has run this task. Every item after the first grasp is unproven:
  - the 15 N pull on a 34 x 26 mm plug: a two-digit pinch needs >= 15 N summed normal force at skin mu ~1.0;
  - the bimanual winding: no harness skill moves a cord around a held handle;
  - tucking the plug in;
  - closing the drawer with everything inside.
- The cord stretch above ~3 N (section 2) means a policy that drags the cord hard sees an elastic cord.
- Self-collision is off. Turns wound on top of each other pass through each other: a wrap reads the same, but a real
  cord's piled-up turns are not modelled.
- The dryer's grip lies on the table, so a full wrap grasp needs the dryer lifted or rolled first (grip_pick_R takes
  it from above).
- Cost: the 56-vertex cord costs ~0.4-0.7 ms per step on top of the body (cord_probe: 0.38 ms at 31 vertices).
