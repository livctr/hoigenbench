# hang_hand_towel: feasibility (2026-11-14)

Status **pending_physics**: the hand towel is MuJoCo 4.0.1 flex cloth (cloth asset A-TOWEL, hand size); the
ring is a rigid fixture (cloth-asset fixture 5.1 `towel_ring`: Moen Y2086 class, 152 mm, on a swinging pin) whose
builder is not written yet (3.14-buildable), and the side wall needs a `wall_panel` furniture type (or the ring
builder carries its own wall plate). The scene does not build today.

## 1. Reach (source/reach.yaml, 2026-11-14)

| contact | side | point (m) | class |
|---|---|---|---|
| heap_R / heap_L | R / L | (0.22, 0.22, 0.77) / (0.10, 0.22, 0.77) | A / A |
| ring bottom, room side | R | (0.54, 0.10, 1.15) | A |
| ring, wall side (pull the threaded end down) | R | (0.575, 0.10, 1.10) | A |
| ring bottom, room side | L | (0.53, 0.10, 1.15) | **C** (crossing the body) |

Hence the text has the right hand thread and pull, the left hand hold the rest of the towel (readings 4-5). No
required contact is class C / D.

## 2. Mechanism rig (to run once the ring builder exists, 3.14)
- the ring hangs still at rest; a 1 N horizontal push at its bottom swings it <= 10 deg and it returns within 2 s
  (damping chosen); its range is +-30 deg (5.1);
- the towel ring holds a 140 g towel without moving (static).

## 3. Physics notes
- Threading a 41 cm wide towel through a 136 mm ring needs it bunched: fine for an inextensible, zero-bending cloth
  (the bunch is geometry, not stretch). Cloth-on-ring friction: cloth 0.3 on metal (chosen); the hanging towel should
  not slide off the ring at rest (rig: 5 s still with ends 10 cm uneven).
- The wall-side end hangs in the 45 mm gap between the ring and the wall (projection 60 mm minus half the 8 mm rod and
  the ring's own plane offset): contact with the wall is allowed in the end state (reading 7).
- 527 vertices at 2.5 cm (31 x 17): within the cloth budget but ~1.5x fold_towel's; self-collision on (the bunch).
- Skin on cloth uses the skin's friction 1.0 (MuJoCo max rule), above the 0.4-0.6 measured for dry fabric (Gerhardt
  2008); this makes holding cloth easier than for a person (known bias).

## 4. Items no body has passed yet
All. First blockers: the cloth pick-up (an earlier study: 0 of 9 pinch-lifts) and holding a bunch while pushing it through
the ring.

## 5. MuJoCo 4.0.1 conversion rig (2026-11-15): FAILS, the task stays pending_physics

The conversion rule: a cloth task moves to draft only with a passing 4.0.1 rig of its core cloth interaction
under real contact physics. Here the core is: the towel picked up by a pinch, threaded through the ring, pulled even,
released, and hanging through the ring on its own. No run passed. Nothing in this task's files was changed
except this section.

**Rig.** hht_rig.py (offline threading
analysis hht_split.py). The task's own parts: `cloth_graded` towel 0.76 x 0.41 m, 0.45 kg/m^2
(140 g), coarse 3 cm, fine 0.75 cm within 8 cm of the grasped corner c10 (590 vertices; c10 + c11: 790); the new
fixture builder `a30_towel_ring` (hoigenbench/sim/objects/a30_towel_ring.py: 152 mm ring, 8 mm rod, on a hinge pin at
its top, swing +-30 deg, or rigid with `swing_deg: 0`); a2_wall's `wall_panel` at x 0.60; a table box. Physics as the
task would declare it: implicitfast, CG, elliptic, impratio 10, noslip 10, standard air (density 1.204, viscosity
1.81e-5). The hand is a two-pad stand-in (two skin capsules, contact v3 skin parameters, on x/y/z slides with
force-limited position servos). Path: press near c10, slide together to raise a fold, squeeze, lift, carry to the
ring, through the ring into the gap behind it, down while the wall-side end hangs higher than the room-side end,
open, slide out sideways, towel alone 4-6 s. Verdict = the rubric's definitions (crossings of the ring plane only
inside the ring, >= 20 % of the MASS on each side, ends within 10 cm, every vertex < 2 cm/s for 0.5 s, no table /
floor contact in the last 2 s).

| run | change | result |
|---|---|---|
| t0, t2, t3 | CG 100 iterations (the scene default) | the solver blows up while the pads squeeze the fold (QACC warning at 1.9-2.0 s), with 389-790 vertices and the stand-in's pad size |
| t1 | CG 300 iterations | stable; fold squeezed and lifted. Needs `physics: {iterations: 300}`: 74 ms/step during the squeeze (790 v); 16-21 ms/step averaged over a whole 20 s run (590 v, standalone, no body) |
| f1, f2 | swinging ring at x 0.555 (the draft layout) | through the ring OK; while the pads go down behind the ring the cloth pulls the ring's bottom toward the wall, over the pads (-7.5 to -8.5 deg); the rod strips the pinch; the towel falls back |
| gA | ring at x 0.544 (60 mm projection to its front, the Moen spec), pads pull down beside the ring | ring swings -16 deg to the wall; pinch stripped |
| gB | rigid ring | pinch lost while pulling down (squeeze only ~3 N: the servo's position overshoot, not its force cap, sets it) |
| hA, hB | lift to 1.40 m, cap 6-8 N | towel dropped at the lift-to-carry turn (squeeze still ~3 N) |
| iA, iB | squeeze overshoot 12.5 mm (6-8 N pinch) | pinch holds through lift, carry, threading and most of the pull; the towel bulk drags across the table to the wall end, and cloth lying on the table beyond the ring plane counts as crossings outside the ring |
| jA, jB | ring moved beyond the table's near edge (y -0.05), towel held up in front of the edge before threading | towel ends about half on each side of the ring plane (mass 0.47-0.53), 18-19 mesh edges crossing inside the ring; but 130-220 crossings outside the ring, all BELOW the ring (the two hanging halves, which do not collide with each other, cross the plane), and still moving at 0.17-0.29 m/s 4-5 s after release |

**The measured gap.**
1. A swinging ring follows the hand: its bottom moves over the pads in the 41-52 mm gap behind it and strips a pinch.
   A rigid ring avoids this (the rubric's C4 would then need a replacement item).
2. A pinch at one corner threads only the corner region. In the jA / jB end states, cutting the mesh where it
   crosses the ring's disc (r + 2 to r + 8 cm) does not split the towel into a room-side end and a wall-side end
   (offline, hht_split.py), so part of the sheet still connects the two ends outside the ring. A person gathers the
   whole short end before pushing it through; the two-pad stand-in cannot gather 41 cm of width.
3. The hanging towel does not come to rest within 4-6 s (0.17-0.29 m/s against the 2 cm/s settle threshold).
4. Rubric measures that need changing before any conversion (not changed):
   - side fractions and the "resting on the table" fraction must be MASS-weighted: cloth_graded's refined corner has
     ~200 light vertices, so vertex counts overweight it;
   - plane crossings below the ring's bottom must not count as "outside" (the hanging halves cross freely); and
   - cloth.through_ring classifies a coarse (3-4 cm) edge draped over a 4 mm rod by its interpolated crossing point,
     which can fall 1-2 cm off the rod: inside / outside then depends on the mesh spacing.
5. Cost: 16-74 ms/step standalone with iterations 300 (more next to the body: 19-30 ms/step measured for a
   389-vertex towel), so a 40 s episode takes roughly 6-25 min of CPU.

**What is needed before trying again:** a gather-type stand-in (or two pinches at both corners of the short
end, brought together) so the whole end goes through; a rigid ring or a swing stop; a longer settle window, or
evidence of how long a real hand towel swings; the rubric changes in point 4, with fakes rebuilt on the graded mesh
(the current fakes use a 31 x 17 grid).


## 6. Towel-BAR attempt (2026-11-15, MuJoCo 4.0.1)

The plan was to swap the ring for a towel bar (a real product of the class). Findings F1-F3 from the cloth screen.
Rigs: bar_settle.py and bar_drape_rig.py.

**F1. The bar must be a cylinder.**
- A flex touches capsules and boxes only at its vertices.
- A 19 mm capsule bar passes straight through the 3 cm towel mesh (0 contacts). A 19 mm cylinder holds the towel.

**Static drape: passes, given gamma.**
- The towel draped over the cylinder bar stays on and hangs even.
- With vertex damping gamma = 1/s (F2) it is still 8 s after a 0.1 m/s kick: v60 0.004 m/s.
- Without gamma it still swings at 2.5 cm/s (COM) and flaps at p99 3-6 cm/s after 8 s. That matches section 5's
  0.17-0.29 m/s.
- The cloth itself has no damping parameter under the standard solver: the edge equality damps stretch only, and
  elastic_damping needs the deformable mode.

**Scripted drape: fails (run b0).**
- Two pad pairs pinch c10 and c11, lift, carry over the bar, lower behind it and release.
- The B pinch drops its corner in the 0.55 m carry.
- The A pads stay caught in the 6 cm bar-wall gap and drag the towel off.
- End: 79 % room side, 0 % behind.

**Status.**
- The task stays pending_physics. Its files are unchanged apart from this section.
- No adaptation was applied.

**Rubric fixes still to make at conversion**, section 5's plus F1:
- mass-weighted sides (taskkit hang_over_bar already takes mass_w);
- no crossings counted below the bar;
- crossing points on coarse edges;
- the bar as a cylinder part.

## 7. Towel-bar drape retry (2026-11-16, MuJoCo 4.0.1): FAIL, stays pending_physics

Rig fold_rig.py prog `drape` (section 6's bar geometry: 19 mm CYLINDER bar between cylinder posts,
z 1.25, 70 mm from the side wall; the 0.76 x 0.41 m towel as a32_cloth, gamma 1/s, refined at c10 / c11, flat on the
table); two pad pairs pinch the right short end's corners, lift to z 1.50 in 2 s, carry 3 s (section 6: 1.5 s) to the room
side of the bar, pause 1 s, go over the bar into the gap, lower behind it, open, withdraw down then outward, away.
Runs d1-d3.
- d1 (pads open along y) and d2 (along x), 0.75 cm zone, 600 MB arena: the arena overflows when the towel reaches the
  bar / gap (8.6 s, 11.4 s), as section 6's b1 (900 MB, timed out).
- d3 (1.0 cm zone, 4 N cap, 2 GB arena, a 9 cm bar-wall gap = a 100 mm-projection bar): no overflow (23 ms/step), but
  pinch A drops its corner during the 0.76 m lift, pad B threads through the mesh (12-37 N kept through the release),
  and the towel ends on the table and floor (not on the bar). FAIL.
Gaps: a corner pinch that lifts a 0.76 m towel clear of the table (section 5's single-corner lift worked at 0.75 cm and 3 N:
on 4.0.1 with gamma its 0.75 cm zone is the one that chatters / overflows here), a release that does not thread the
capsule pads through the mesh (slide out along the capsule axis, as fold_rig h10), and the contact load of a towel
pressed into a narrow bar-wall gap.


## 8. Rig 1 (2026-11-24): threading shown once at nominal, NOT robust; not ready for L1

**Scene now declared (task.yaml scene.objects; were pending_objects).** wall_panel face x 0.60; `a30_towel_ring` with
the new opt-in `seg_type: cylinder` (24 cylinder segments: a flex falls through capsules; default capsule
output byte-identical to before); towel `c7b_cloth` 0.41 x 0.76 m, 0.14 kg, 15 x 27 (2.9 cm, even
cell count across), 1.5 cm refine zones at the two short hems' centres, gamma 1/s, 495 vertices; physics iterations
300 + standard air. Scene changes (documented in task.yaml):
1. Ring bottom 18 in (0.457 m) above the table top (was 16 in; both ends of the sourced 16-18 in range, Hunker 2020):
   an evenly hung 76 cm towel clears the table by 7.7 cm instead of 2.6 cm, so the 10 cm evenness tolerance (+-5 cm)
   does not put an end on the table (E5 forbids table contact). reach.yaml ring points moved up 4.7 cm.
2. The towel starts FLAT (the cloth builders have no crumpled shape): text.md still says "crumpled" (rubric.md section 10).

**Rig.** hht_thread.py (run.sh <tag> k=v; seeds.sh). The task's ring (on its
swinging pin), wall, table top and towel; no body, no glue, MuJoCo 4.0.1, CG 300, 5-9 ms/step. Hands: two
`Pinch` carriers (disc pulps r 8 mm = 16 mm fingertips, squeeze axis vertical, servo pinch 6 N, arm cap 20 N,
compressed-thickness stop 2 mm). Start: the towel held open and flat in the air by its two short hems' centres (the
state after a shake-out; the pads start 4 mm from the cloth's mid-surface). Program: L brings its hem to x 0.30 (the
towel hangs as a U between the hands = "the left hand holds the rest"); R carries its hem through the ring at the
ring centre's height to x 0.580 (the 41 mm ring-wall gap; a 16 mm pulp fits), down behind the bottom rod, and pulls
down 0.36 m below the rod; L lets go at 5.2 s; R opens and slides out along -y; towel alone 8 s.

| run | change | result |
|---|---|---|
| b0 | pads open only 12 mm, hem through 3 cm above the ring centre | fed through (33 edges inside, 0 outside, 43 % of the mass wall side) but L's "open" pads still jam the bunched hem (8.7 N): R strips, ends 23 cm uneven, ring pulled 27 deg |
| b1, d0, d1 | through 3-4.5 cm above the centre | the hem's wings catch on the ring's upper arcs (chord 106 mm there): R jams (to 72 N) or loses the hem |
| **e0** | **through at the ring centre's height (zin 0), pads open 50 mm** | **threaded while held from 5.6 s; after release 42 edges cross inside the ring, 58 % of the mass on the wall side, the two ends' lowest points 0.9 cm apart, every vertex < 2 mm/s, no hand, no table contact (lowest point 7.4 cm above the table), ring swing peak 11 deg (C4 full <= 20). E5 (with crossings below the ring not counted as outside) at 16.6 s. Pad normal load peak 32 N (R), 12.5 N (L)** |
| e1 | 1.5 cm below the centre, pull 0.40 | R loses the hem at the ring; towel on the floor |
| f_s0-s5 | e0 + seeds (zin +-1 cm, pull +-2 cm, L x +-3 cm, release +-0.3 s, speeds x 0.85-1.2) | **0 of 6**: s0 / s2 R keeps a jammed hem; s1 / s5 threaded while held (10-11 s) then the towel leaves the ring (floor); s3 / s4 only 4-10 % of the mass ends on the wall side or it slides out |

**What this shows and what it does not.**
- Shown once (e0): on the real ring, a finger-size, force-capped pinch feeds the hem through the ring, pulls it down
  on the wall side, lets go, and the towel hangs through the ring on its own, even to 1 cm, still, off the table.
- NOT robust: 0 of 6 perturbed runs. The hem held at ONE point has 20 cm wings that must funnel through the 136 mm
  ring; a centimetre of height decides whether they pass or catch. Section 5's remedy stands: gather the short end first
  (two pinches at the corners brought together, or a pinch on a pre-gathered bunch) so the bunch is narrower than
  the ring; and release only once the capstan balance holds (s1 / s4 / s5 slid out after the release).
- The rubric AS WRITTEN fails e0: `through_ring` counts 197 crossings "outside", all BELOW the ring's bottom, where
  the two hanging halves lie against each other on both sides of the (swinging) ring plane. -> a rubric change (rubric.md section 10).
- R's path (through the ring, then straight down behind the bottom rod) is a pulp-only path: a real hand's
  fingers reach through the ring, but the palm cannot follow them down behind the rod. The text's own sequence
  (push through, let go, take the part that came through from below and pull it down) needs a release with the
  pushed-through end staying put (capstan: a 10 cm tail holds ~0.3-0.45 N of room-side pull at mu 0.3) and a
  re-pinch below the rod: not rigged.
- Not rigged on this scene: the pick-up from the table (a pinch lab: 3 of 4 flat pick-ups of a 0.41 x 0.66 m towel)
  and the shake-out (E3 / X1 / C1; not success-gating).
- Reach on body v4 and taskcheck: see below (16 cloth starts with
  the body take > 10 min in total). New reach.yaml points: hold_rest_L,
  ring_through_R, pull_low_R.
- refcheck not run: the only shared-library edit is the opt-in `seg_type`; the
  default ring XML is byte-identical to before and no reference task uses the builder.

**Rubric changes proposed (see rubric.md section 10).** Crossings below the ring's bottom are not
"outside"; mass-weighted side / resting fractions and the rubric's mesh constants on the graded 495-vertex
mesh (fakes rebuilt); text.md "crumpled" -> "lies flat" (or a crumpled builder shape).

**taskcheck result.** `hgb taskcheck hang_hand_towel --write-rest --starts`: READY (~20 min: 16 cloth
starts with the body). Reach on body v4: heap_R A, heap_L A,
ring_bottom_room_side_R A, ring_wall_side_R A, hold_rest_L A, ring_through_R A, pull_low_R B; ring_bottom_room_side_L C
(not required, reading 4).

## 9. Rig 2 (2026-11-24): full-chain hand rig; pick-up + hand-over shown, threading NOT; not ready for L1

**Rig.** hht_hand.py (run.sh <tag> k=v; seeds.sh). Same scene and physics as section 8,
but the towel starts in its OFFICIAL pose (flat on the table) and both hands keep one pose (pulps side by side,
squeeze axis along y, so an opened pinch lets hanging cloth fall free; section 8's vertical squeeze axis left the cloth
draped over the lower pulp, which is what carried the towel back out in f_s1 / f_s5). No glue. Program: L gather-pinches
the left short hem's centre on the table and lifts (the towel hangs from one point); R pinches the bunch `dPL` below; L
lets go and re-pinches `sL` lower ("holds the rest"); R carries the end through the ring `zin` above the centre, 1.5 cm
past the ring plane, lowers to just above the rod, opens, backs out through the ring, comes up from below on the wall
side of the rod (pulps between the rod plane and the wall, x tracks the swung rod), pinches, pulls down `D` while L
feeds; L opens, R opens. Checks use the task rubric's own `ring_cross` (with the rubric.md section 10 changes).

| run | what | result |
|---|---|---|
| a0-a2 | pick 1.2 cm from the hem (dip 0-4 mm) | pinch forms (7 N) but the hem pulls out during the lift (one 1.5 cm cell row behind the pads) |
| a3 | pick 3 cm in (inside the hem's refine zone), peel up 0.3 m first | held through the lift; lost at 4.45 s on R's parked pads (27 N snag): R now parks beside the body |
| a4 | pick 4.5 cm in (2.9 cm cells) | gather too coarse, lost at 2.7 s: the pick must stay inside the 3 cm refine zone |
| **a5** | **a3 + R parked aside** | **pick-up from the official flat start: held from 0.85 s (E2), 86 % of the towel off the table at 5 s, pad load 11 N; hand-over: R pinches (5-7 N), L lets go, L re-pinches 0.40 m lower (9.8 N)** |
| a6 | full chain, pulp discs | R passes the ring (45 edges inside at 11.9 s, ring swing 16.5 deg) but only 0.5-3.4 % of the mass is on the wall side; after R opens nothing stays behind the rod; R re-pinches nothing; L's open pads keep the bunch (28 N jam at og 5 cm) |
| b0 | R = finger-length pads (rod, r 8 mm x 6 cm), 6 N | the bunch slides in the clamp: hem 21 cm below R |
| **b1** | **finger-length pads, servo 10 N (19 N measured), 6 cm below the hem** | **the whole bunch is clamped: after L lets go the hem corners drop only 1.8 cm (pulp discs: 10 cm)** |

**Findings.**
1. Pick-up on this scene works (a5), with a human load, only inside the hems' 3 cm refine zones (>= 3 cm in from the
   hem), with a peel-up before the carry. Shake-out: not rigged; E3 is not success-gating (rubric.md: only X3 on E5).
2. A 16 mm pulp pinch cannot gather this towel. Held by one point the mesh bunch is wider than the pulps (the cloth has
   no self-contact but 1.5-2.9 cm cells cannot fan-fold), so a pulp pinch 9 cm below the hem holds one patch and the
   towel re-hangs from it as a cone: hem corners 20-22 cm below the pinch (tail_at_feed 0.197). Only a ~10 cm cap
   around the pinch clears the bottom rod (0.5-3.4 % of the mass); the wings stay on the room side and the cap comes
   back when R opens. This is the same wing problem as section 8, now shown from the official start.
3. Finger-length pads at 10 N do clamp the whole bunch (b1). That is the gather to build on: the tail above the clamp
   is then <= 6 cm and the hem corners hang with the rest. Not yet fed: 6 cm pads along x cannot pass 1.5 cm behind
   the ring plane with the whole clamp (41 mm ring-wall gap); pads along y (fingers parallel to the wall, squeeze
   axis x, clamp 3.5 cm thick) fit the gap, but the tail must be laid off the fingertip end before L lets go, or it
   drapes over the wall-side finger and comes back out with it.
4. The ring-cloth friction is 1.0 (a30 PROP) and the cloth has no self-contact: a tail behind the rod
   holds by capstan e^pi = 23x, and a free-hanging room side of 0.8 N needs ~19 N of pull: L must feed slack from
   above-front (the rig's Lh -> Lf path) or R's pinch slips at 6 N.
5. L's "open" 5 cm pulps still hold the bunch draped between them (a6, 28 N): L must back out along -x before it
   moves, or open wider.
6. refcheck for rig 1's opt-in a30_towel_ring `seg_type`: gfci 98.30, open_lever_door 98.23, push_in_chair
   98.40, tv 49.25, dw 90.97 = baseline.

**Not shown: E4 / E5 from the official start; seeds 0 of 0 run.** Exact blocker: no gathered-end feed that leaves >= 20 %
of the mass path on the wall side after the first release.

## 10. Rig 3 (2026-11-24): finger-clamp gather + lay-off shown; feed through the ring NOT; not ready for L1

**Rig.** hht_feed.py (run.sh <tag> k=v; seeds.sh; ser.py <json> [t0] [keys] prints the series;
sheet.py <tag> t1,t2 makes a contact sheet). Same scene and physics as sections 8-9, official flat start, no
glue, no cloth self-contact change, no scene / rubric / shared-library edit. Stand-ins: L = thumb + index pulps
(discs r 8 mm, squeeze y); R = the right hand's lateral clamp, two finger-length pads (r 8 mm x 6 cm) lying ALONG y
(squeeze axis x, mount quat, compressed-thickness stop 1 mm); Q = the same right hand re-posed as a pulp pinch
(squeeze y) for the re-pinch behind the rod (leaves its park only after R is parked). Program: L table pick-up (a5) ->
R clamps the bunch 8.5 cm below L, 2 cm off-centre (fingertip end 1 cm past the bunch) -> L lays the end over R's
fingertip end (+y) and lets go -> L takes the rest below the clamp (aimed by sight) -> R carries the clamp through
the ring 10 cm above the bottom rod to 0.8 cm behind it, lowers, opens 2 cm, leaves, parks -> L lowers the rest under
the rod, lets go, re-takes it 36 cm below the rod -> Q comes in from the right below the ring, pinches the end 3.5 cm
below the rod and pulls while L lifts the rest (slack) until the SEEN hem is `Dh` below the rod (blended stop) -> L,
then Q let go. The stages after R's release are coded but have never run with cloth behind the rod.

| run | what | result |
|---|---|---|
| c0 | clamp squeeze x, stop 2 mm, lay-off 7.5 cm sideways | lay-off over-stretches the end (L 25 N), the clamp is stripped (fR 5 -> 0 N), towel on the table |
| c1, c2 | shorter lay-off (dPL 0.085 / 0.10), stop 2 mm | the end lies off the fingertips, but the clamp holds only 3-11 N and the hem creeps (tail 0.10 -> 0.19-0.24 m) |
| **c3** | **stop 1 mm, clamp 2 cm off-centre, servo 10 N** | **clamp holds the whole bunch at 11-12 N through the lay-off and L's release (hem 13-14 cm below the clamp, steady 9.3-10.8 s); R passes the ring (36 edges inside, 0 outside)**; the rest, hanging from the clamp, drapes on the bottom rod and pushes the ring to its wall stop (swing -16.5 deg = rod +2 cm): the clamp ends in FRONT of the rod; after R opens everything falls to the room side (back <= 3 %) |
| c4 | stop 2 mm, servo 14 N | clamp 4-6 N, same end |
| d0 | L takes the rest 11 cm below the clamp, aimed at the seen band's centroid | L pinches beside the bunch (centroid 5 cm off, wings), 2.4 N then 0; ring to its stop again; nothing stays |
| d1, d2 | L aimed straight below the clamp (sL 0.11 / 0.09, L servo 6 / 10 N) | L holds <= 1.1 N, 0 from 11.8-12.8 s (7 / 1 vertices in its band: a pulp finds no gathered cloth there); ring -16.5 / -15.9 deg; back <= 5 % |

**Findings.**
1. The gather exists now in the pose that fits the ring-wall gap: a finger-length clamp along y with a 1 mm stop
   holds the whole bunch at 11-14 N (c3, d0, d1; 2 mm stop: 3-6 N, slips), and L can lay the short end off R's
   fingertip end without stripping it if the clamp sits 2 cm off-centre and the end is 8.5 cm long (L 12-25 N peak
   during the lay: still high; shorten `lay_y`).
2. The clamp with the end passes the ring cleanly (inside 36-69, outside 0; d2 20 outside once).
3. **Blocker: the ring swings.** The ring is a free pendulum with a wall stop at 16.5 deg. The rest of the towel
   (1.2 N) hanging from a clamp that is carried over the rod leans on the rod and pushes it 2 cm to the stop. The
   release point (rod at rest + 0.8 cm) is then in front of the rod, and behind the swung rod only 2.0 cm are left:
   a 16 mm pad plus cloth does not fit. So the rest MUST be held off the rod during the feed (the text's "left hand
   holds the rest").
4. An L PULP pinch cannot hold the rest just below the clamp (d0-d2, <= 2.4 N, lost within 1.5 s): same cause as
   section 9 finding 2 (one patch, no gathered cloth).

**Not shown: back > 0 after the first release; re-pinch; even pull; E4 / E5; seeds 0 of 0 run.**
**Next (in order).** (a) Make L a second finger-length clamp (style rod, hl 0.03, min_gap 0.001, quat as R, 10 N) for
its hold of the rest ~10 cm below R (trig_L1), carried to `pk` (6.5 cm in front of the ring, 4 cm above the rod top)
so the cloth R -> L never loads the rod; check swing < 3 deg at R_through and `back_after_open1` > 0.05.
(b) If the ring still swings: give R a pitch hinge (about its pad axis), stay in front of the rod and tip the end
through the ring so it hangs behind the rod; release needs the rest held by L on a line above the rod.
(c) Then the coded stages: Q re-pinch (y aimed by sight), feedback pull to `Dh` 0.36, L / Q release, seeds.sh.

## 11. Rig 4 (2026-11-26): first full chain to an even hang (1 nominal run); not ready for L1

**Rig.** hht_m.py (copy of rig 3's hht_feed.py; run.sh <tag> k=v; ser.py). Same scene and physics: the
official ring (swing 30), flat start, no glue, MuJoCo 4.0.1. New: M = the LEFT hand re-posed as a finger-length clamp
(pads r 8 mm x 6 cm along y, squeeze x, 10 N, 1 mm stop). It comes in along its fingers after L's lay-off and park.
Opt-ins: `rdown=1` (R goes down the ring-wall slot behind the rod, opens 20 %, leaves DOWNWARD under the ring) and
`ring=k:v` (scene-variant test only).

| run | change | result |
|---|---|---|
| m0 | M holds the rest (rig 3 step 2) | M holds 11-13 N from 12.6 s until Q closes (8.4 s, no loss): **rig 3's L-hold blocker gone**. The ring still swings -13 to -16 deg in the feed; back after release 1.8 % |
| m2 / m3 | dPL 0.045 / 0.055 | measured cause of the swing: the TAIL (end laid over R's fingertips) hung 0.12-0.16 m below the clamp, more than the feed height over the rod (zin 0.10), so it dragged over the rod from the front. Tail 0.06-0.10 m: back after release 13 % / 7 %, E4 once (m3) |
| m6 / m7 | + near-fixed ring (swing_deg 1) | swing peak 1.4 deg, but back at Q's close only 7.7 / 6.7 %: R's retreat back through the ring drags the end out (inside 75-90 -> 0-3). **A fixed ring alone does not remove the blocker: no scene change filed** |
| m8 / m9 | R open gap 3 cm | R loses the hand-over (towel on the floor) |
| m10 | dPL 0.045, sL 0.13, **rdown=1** | the end stays through (inside 40-57 after R's exit); Q gets the end at 20.9 s and pulls; even while held at 24.3-25.3 s (drop diff 0.9-5.5 cm); the pull overshoots (stop at Dh 0.36): the back hem ends on the table, drop diff 0.33 m |
| **m12** | **m10 + Dh 0.28** | **PASS: E2 0.85 s, E4 17.1 s, E5 33.05 s; end: hands off from 28.3 s, 36 edges inside the ring and 0 outside, front / back 0.41 / 0.59, drop diff 4.1 cm, lowest point 12.8 cm above the table, vmax 0.6 cm/s** |

**Why this is not an L1 claim yet:**
- One nominal run, no seeds. m10s1 (seed 1) lost the pick-up at the start (towel still on the table at 8 s).
- Pad loads are far above a human pinch: R peaks at 49.6 N and M at 59.9 N (the R-M tug while R descends the slot
  with M holding 6.5 cm in front, 15.8-17.3 s). Q peaks at 54.7 N in the slot. The servo target is 10 N.
- The ring swings 26 deg as R leaves downward at 17.3 s (C4 is manner only, ramp 20 -> 40 deg).
- Body-faithfulness of `rdown` is not checked. A finger-length clamp, 35-40 mm thick across x, goes down the 41 mm slot
  between the rod and the wall, 3 cm below the rod. Rig 1's note applies (fingers can pass the ring, the palm cannot follow
  them down). A v4 reach check for this path is not done.

**Next:**
- Run seeds on m12 (`seed=0..5`). The seed draw perturbs the pick-up too, so add a pick-up-only retry or narrow pick_dx / pick_dy.
- Cut the R-M tug: M at Lkx 0.045 / Lkz 0.06, or let M follow R down by 3 cm.
- Slow R's downward exit to cut the swing.
- Check Q's 54 N: Q is probably pressing the wall.
- Then reach-check the slot path on v4, or replace it with fingertips-only (pulps) for the slot part.
No scene, rubric or shared-library edit.
