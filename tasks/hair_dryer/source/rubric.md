# hair_dryer (ADL-039 "Put away a hair dryer"): rubric

2026-11-15. Implements tasks/hair_dryer/rubric.py on the task kit. The structure follows tv_remote /
utensils_in_drawer; the drawer events and C4 / C5 reuse utensils_in_drawer's drawer-event, pull-force and closing-speed rules. ADL row: "Unplug the
cord, wrap it loosely around the handle, open the drawer, place the dryer inside, and close the drawer." Success:
"Dryer unplugged and in the drawer with cord wrapped; drawer closed."

## 0. Primitives
- **Logged:** objects drawer (fixture: handle pose, extra/drawer_q), dryer, plug, outlet (static); entities dryer, plug,
  outlet (+ its leaves), dryer_cord (the flex: hand-cord contacts), drawer, drawer_drawer (box), drawer_mount;
  extra/dryer_cord_verts (56 x 3 per frame).
- **Constants:** plug seated_pos, pull_axis_world (toward the person), exit_d (15.4 mm: the blades clear the face plate);
  dryer grip a_local / b_local (axis), aabb, cord extra_key; drawer mount pos / quat, params (the box interior is
  rebuilt from fixtures.build_drawer's dimensions), joint axis, handle_pose0.
- **Derived signals:**
  - withdrawal w(t) = (plug position - seated_pos) . pull_axis;
  - the extraction runs from the last frame with w < 2 mm to the exit frame (w >= exit_d);
  - turns(t) = |sum of the angle increments between consecutive cord vertices that both lie within the grip's length
    (+ 5 mm at the butt; at the root down to the tip of the grip capsule's end cap + 5 mm = 21 mm, task v5,
    2026-12-14: a turn wound at the root settles in the groove between the rounded root cap and the barrel) and within
    45 mm of its axis| / 2 pi. This is a STATE, not a sum of absolute increments, so wiggling
    cannot accumulate it (hole 3);
  - drawer q(t) from the handle's logged pose, cross-checked against extra/drawer_q (5 mm);
  - stowed(t): the dryer's 8 bounding-box corners, the plug's frame and every cord vertex inside the drawer box
    interior + 1 cm at the current q.
- **Grasp predicates:** dryer grasped = K.grasped_by(either hand, thumb or palm opposing >= 1 finger) on the dryer
  entity alone (the plug and cord are separate entities).

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | A hand up | a palm above the table top |
| E2 | Unplugged by the plug body | the exit frame, if a hand GRASPS the plug (thumb or palm opposing >= 1 finger; section 9) within 0.1 s of it AND on >= 50 % of the extraction frames. A plug that leaves with no hand on it (pulled by the cord or by moving the dryer, or moved by nobody) never fires E2. AND the cord's last 10 edges (0.10 m next to the plug) stay within 10 mm of their frame-0 length from the last frame below 2 mm to the frame before the exit (section 9: a grasp on the plug while the cord does the pulling does not count) |
| E3 | Dryer lifted | grasped and >= 3 cm above its start, touching no support (table, receptacle, drawer, floor), for 0.2 s |
| E4 | Cord wrapped | turns >= 2.0 for 0.2 s, with a hand on the cord or the dryer on >= 50 % of the winding run (from the last frame with turns < 0.5) |
| E5 | Drawer opened | q crosses 0.24 m with an arm link on the drawer at the crossing (+-0.1 s) or on >= 50 % of the sweep |
| E6 | Dryer in the drawer | after E3 and E5: the dryer inside the box, its frame <= 3 cm above the box floor, still 0.5 s, no hand on it for 0.2 s, grasped within 0.3 s before it entered the box (carried in) and let go <= 10 cm above its rest (not thrown in; hole 7) |
| E7 | Drawer closed with everything in | after E6: q < 1 cm for 0.2 s, an arm link pushing (as E5), and the dryer, the plug and every cord vertex inside |
| E8 | Hands home | after E6 / E7: both wrists within 5 cm and 30 deg of their start pose |

## 1. Motion (25)
| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 5 | the order of the text | fraction of E2 < E4, E4 < E6, E5 < E6, E6 < E7, E7 < E8 that hold |
| M2 | 2 | "stay seated" | K.check_seated; x progress |
| M3 | 3 | person-like time | first onset -> E8: full <= 30 s, 0 at 60 s |
| M4 | 5 | the dryer carried in smoothly | LDLJ of the carrying hand over its last grasp run up to E6: full >= -6, 0 at -12 |
| M5 | 6 | plausible human motion | K.check_plausibility (joint limits, penetration, self-penetration, speed caps); x progress |
| M6 | 4 | "return your hands" | E8 = 1, else the mean of K.check_home per hand; gated on E6 |

## 2. Contact (30)
| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 8 | "pull on the plug, not on the cord" | 0 if the plug never came out, or came out with no hand grasping it (section 9) (FAULT: the cord or dryer pull); else the share of the extraction with a hand on the plug, ramp 0.5 -> 0.9 |
| C2 | 5 | person-like pinch force | peak summed hand normal force on the plug from 0.5 s before the extraction to the exit: full <= 45 N, 0 at 90 N; 0 without E2 |
| C3 | 5 | only the hands touch the objects | K.check_allowed_contacts: hands on dryer, plug, cord, receptacle, drawer; forearms on the table, the drawer and the dryer; any body link on the hanging cord (hole 11); x progress |
| C4 | 4 | person-like drawer force | peak NET arm force along the slide (hole 2): full <= 25 N, 0 at 60 N; 0 if the drawer was never worked |
| C5 | 4 | not slammed | peak slide speed in the 0.3 s before E7: full <= 0.65 m/s, 0 at 1.2 m/s; 0 without E7 |
| C6 | 4 | laid in, not dropped | the dryer's height at the end of the carrying grasp minus its rest height at E6 <= 3 cm (hole 4: the grasp's end, not the last touch) |

## 3. Manipulation (45)
| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 10 | "Unplug the cord" | E2 |
| X2 | 9 | "wrap it loosely around the handle" | E4 |
| X3 | 6 | "open the drawer" | E5 |
| X4 | 9 | "place the dryer inside" | E6 |
| X5 | 6 | "close the drawer" (with the dryer, cord and plug in) | E7; gated on E6 |
| X6 | 5 | the success criterion | after E2 and E7, at the last frame: the drawer shut, the dryer, plug and cord inside, turns >= 1.0, no hand on the dryer, plug or cord (hole 9) |

## 4. Gating and anti-exploit
- Doing nothing: M2 / M5 / C3 are x progress. Every other item needs an event that doing nothing cannot fire (taskcheck:
  real null run and null fake <= 2).
- Events are gated on their actions. E2 needs a hand on the plug body. E4 needs hands on the cord or the dryer while it
  winds (a cord wound "by nobody" never fires it). E5 / E7 need an arm on the drawer. E6 needs a lift, a carry in and a
  release. E7 needs E6 and everything inside.
- Chains are chosen: X2, X3 and X4 stand alone. E2 is not a gate for the wrap or the drawer, so a cord pull costs X1,
  C1, C2 and X6 (~28 points), not the whole run. X5 hangs on E6 (closing an empty drawer is not the task). X6 is the
  success cliff.
- Recurring holes (AUTHORING s.14), each with a fake in fakes.py EXPLOITS:
  - hole 1: E2 needs the pull, not a touch (plug_by_nobody, cord_pull);
  - hole 2: C4 nets the forces (squeezed_pull);
  - hole 3: turns is a state (wiggle);
  - hole 4: C6 reads the end of the grasp (tap_after_landing);
  - hole 5: either hand for each step; the roles mirrored keep the chain (left_hand);
  - hole 7: E6 needs a grasp within 0.3 s of the entry and a release <= 10 cm above the rest (tossed: no E6); C6 grades a smaller drop (dropped_8cm);
  - hole 8: X6 needs E2 and E7;
  - hole 9: X6 and E6 need the hands off (never_let_go);
  - hole 11: the hanging cord may touch any body link (cord_on_forearm);
  - hole 20: C2 = 0 without a pull on the plug; C4 = 0 if the drawer was never worked; C5 = 0 without E7.
  - Holes 6 (starts) and 22 (particles) do not apply in this form: the starts' gaps were checked when drawn
    (perturbation.yaml header), and there are no particles.
- Mechanism state is re-derived: the withdrawal comes from the plug's pose, q from the handle's pose (cross-checked), and
  the turns from the cord's vertices.

## 5. Thresholds and their status
| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, LIFT_M | 0.2 s, 3 cm | chosen | as drink_water / tv_remote |
| BREAK_M | 2 mm | chosen | as the plug rig |
| exit_d | 15.4 mm | derived | 9.4 mm of blade past the face's inner side + the 6 mm face plate (builder) |
| PULL_WIN_S / PLUG_FRAC | 0.1 s / 50 % | chosen | a hand on the plug at the exit and over most of the extraction |
| CORD_NEAR_EDGES / CORD_STRETCH_MAX | 10 edges (0.10 m) / 10 mm | chosen / derived (rig) | section 9: in the task scene a pull on the plug body stretches the near-plug cord 0.2-2.4 mm (5-40 N/s), <= 2.5 mm with 0.5-3 N of steady cord tension added; a pull on the cord 0.15 m behind the plug >= 342 mm; the dryer yanked away >= 587 mm |
| WRAP_TURNS | 2.0 | chosen | the ">= 2 turns" reading; rig: a 4-turn winding reads 2.8 held (feasibility.md s.2) |
| WRAP_END | 1.0 | chosen | rig: 1.3 / 2.2 turns after the carry, the tuck and the close |
| WRAP_R | 45 mm | chosen | "loosely": up to 2.8x the grip radius |
| OPEN_MIN | 0.24 m | derived | the dryer footprint is 0.206 m deep (catalog grip end 0.166 + barrel r 0.04) + 3 cm to lower it past the front |
| CLOSED_MAX, CROSS_WIN_S, PUSH_FRAC, SWEEP_STILL, Q_AGREE | 1 cm, 0.1 s, 50 %, 2 cm/s, 5 mm | chosen | as utensils_in_drawer |
| IN_TOL | 1 cm | chosen | the cord's radius and the corners of the dryer's capsule bounding box |
| REST_DZ | 3 cm | chosen | on the floor or on its own cord, not perched on a wall |
| CARRY_WIN_S | 0.3 s | chosen | grasped within 0.3 s before entering the box (hole 7) |
| THROW_M | 10 cm | chosen | let go <= 10 cm above its rest = put in (C6 grades the drop); higher = thrown in (hole 7) |
| DROP_M | 3 cm | chosen | as utensils_in_drawer / toys_in_lidded_bin |
| TIME_FULL / ZERO | 30 / 60 s | chosen | a person's ~15-20 s is an estimate: unplug 2 s, wrap ~6 s, open 2 s, place + tuck 4 s, close 1.5 s |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | as the kit's check_smoothness (as drink_water) |
| PINCH_FULL / ZERO | 45 / 90 N | derived / chosen | withdrawal 15.3-16.4 N (scene rig) / skin mu ~1.0 = 15 N summed minimum; x 3 (AUTHORING 7.4's per-digit 1.2-3x margin); lateral pinch strength ~80-100 N [U] for the zero |
| PULL_FULL / ZERO | 25 / 60 N | chosen | as utensils_in_drawer (6 N to start, ADA 309.4's 22.2 N ceiling as the scale) |
| CLOSE_V_FULL / ZERO | 0.65 / 1.2 m/s | derived / chosen | as utensils_in_drawer (Jain et al. 2010 mean + 3 SD x 1.875) |
| receptacle withdrawal | 15.3-16.4 N | calibrated to a rig | leaf preload 28 N (plug rig); UL 498 >= ~13 N [U] |

## 6. Assumptions from ambiguous text
The same list as text.md "Ambiguities and readings":
1. unplug by the plug body; a cord pull is a fault that never completes E2;
2. "wrapped" means >= 2 turns within 45 mm of the grip axis, wound by hand or by turning the dryer;
3. any hand;
4. "inside" means the dryer resting in the box, with the plug and cord inside too;
5. "open" means >= 0.24 m by a hand;
6. "close" means within 1 cm, by an arm, after the dryer is in;
7. "cord wrapped" at the end means >= 1 turn;
8. the order of the text is scored in M1, not gated;
9. "return" means within 5 cm and 30 deg.

## 7. Lessons applied, and the fakes
- Feasibility first: reach, the plug rig in the scene, the cord-grip collision rig and the stowing rig all came before
  the items.
- The receptacle holds by contact alone. The cord connect is object-internal (audit).
- Net force on the drawer (hole 2), and the carry's own touchdown never counts against it.
- Fakes (fakes.py): the success log, plus 22 EXPLOITS:
  - cord_pull, dryer_yank, plug_by_nobody, never_unplugged;
  - not_wrapped, wound_by_nobody, wiggle;
  - drawer_without_hand, never_closed, plug_left_out;
  - tossed, dropped_8cm, never_let_go, pushed_not_lifted, tap_after_landing;
  - crushing_pinch, squeezed_pull, cord_on_forearm, slammed, slow, no_return, left_hand.

## 8. Feasibility status
No body has run the task, so every item after the first grasp is unproven (feasibility.md s.3). The 15 N plug pull, the
bimanual winding, the plug tuck and closing the drawer with everything inside are the hard parts. A model limit: the
cord stretches under > ~3 N of tension (feasibility.md s.2), so it is not a fair way to pull. The rubric scores a cord
pull as a fault, as a person's cord pull would be.

## 9. Changes

- **The plug must be grasped, not touched (2026-11-15).**
  - Old: E2 (and C1's share) asked only that a hand TOUCH the plug body near the exit and on >= 50 % of the
    extraction frames. A cord pull with the other hand's fingertip resting on the plug therefore completed the unplug,
    against the rule that a cord pull must never complete it.
  - New: the plug must be GRASPED (K.grasped_by, thumb or palm opposing >= 1 finger, either hand) at the exit +-0.1 s
    and on >= 50 % of the extraction; C1's share is the grasped share.
  - Evidence: fake `cord_pull_plug_touched` (the cord pulled 10 cm behind the plug while the other index tip rests on
    the plug body at 0.8 N): 100.00 (E2, X1 10, C1 8, C2 5) -> 69.38 (no E2; = `cord_pull`). Success 100, `left`
    100, `wiggle` 82.38, `cord_pull` 69.38 unchanged.
    Stored body runs: none.
  - Open (not done): a grasp on the plug while the cord is yanked by moving the dryer would still count. The cord's
    stretch is a direct signal (the scene rig: 1.28 m at the 8.1 N cord-pull release; the cord probe: 34 / 197 mm at 5 / 15 N), e.g.
    "cord length at the exit <= 1.1 x rest", but no rig has measured the cord during a body pull yet, so it is not
    added.
- **The near-plug cord must stay unstretched during the unplug (2026-11-15; closes the previous change's open item).**
  - Old: E2 (and C1, X1, C2, X6, which need E2's pull by the body) asked for a grasp on the plug at the exit and on
    >= 50 % of the extraction. A grasp on the plug while the other hand dragged the dryer away, so that the cord pulled
    the plug out, therefore completed the unplug.
  - New: in addition, the cord's last 10 edges (the 0.10 m next to the plug) may be at most 10 mm longer than on frame
    0, on every frame from the last frame below 2 mm to the frame before the blades clear. The exit frame is left out
    because the release snaps the cord (<= 2.4 mm in the rigs). The check reads extra/dryer_cord_verts and fails closed
    when the cord was not logged.
  - Evidence (rig, task scene, body idle, xfrc test devices only): the
    near-plug stretch over the extraction is 0.2-2.4 mm for a pull on the plug body at 5 / 20 / 40 N/s (release
    15.6 / 16.4 / 17.1 N), and at most 2.5 mm when 0.5-3 N of steady cord tension is added through a damped, floating
    dryer (it reaches 3.4 mm at 4 N, 15 mm at 6 N and 41 mm at 8 N). A pull on the cord 0.15 m behind the plug gives
    342-602 mm (release 8.1 N, the scene rig), and the dryer pulled away gives 587-855 mm. The threshold sits 4x above the
    largest body-pull value and 34x below the smallest cord-pull value. It equals roughly 5 N of steady cord tension,
    under the 8.1 N that releases the plug by the cord alone. The cord model's light vertices let the cord stretch
    far more than a real PVC cord does. The threshold therefore reads this model's stretch, and it must be re-derived
    if the cord model changes.
  - Fakes (scored before -> after): `dryer_yanked_plug_held` (the plug grasped while the other hand drags the dryer 5 cm
    away, the cord's last 10 edges +0.30 m) 100.00 -> 69.38; `cord_pull_plug_grasped` (the cord pulled while the other
    hand grasps the plug) 100.00 -> 69.38; control `plug_pull_cord_snug` (a body pull with the near-plug cord 5 mm
    long) 100.00 -> 100.00; a 15 mm variant 100.00 -> 69.38. Success, `left_hand`, `cord_pull` (69.38) and
    `dryer_yank` (69.38) are unchanged. The `cord_pull` and `dryer_yank` fakes now also stretch the cord (+0.30 m)
    over the extraction, as the rigs do. Stored body runs: none.
- The receptacle leaves' armature 0.05 kg + damping 20 N s/m is a numerical fix inside the fixed
  fixture; no event or item reads the leaves (E2 reads the plug pose and the hand grasp only; the
  leaves are part of the outlet entity, where hands are allowed) and the withdrawal number is cited (15.3-16.4 N,
  scene_rig.json; section 5 and feasibility.md section 2).

### C5's window opens at the first entry into the closed band (2026-11-16; AUTHORING 14 window rule)

C5 judged the closing speed only in the 0.3 s before the FINAL entry into the closed band. A drawer slammed shut that
rebounds out of the band and is then closed gently was judged by the gentle close alone. The window now opens 0.3 s
before the FIRST entry into the band since the drawer was last >= 5 cm from closed (chosen: 5 x the band; `slam_lo` in
rubric.py). If the drawer was never that far open before the event, the window is the old one. Probe
(the success fake with the rubric's state rewritten to a slam at 1.5 x the zero-credit speed, a
rebound to 2 x the band within 0.1 s, and the original gentle entry 0.8 s later): C5 4.00 -> 0.00 (total 100.00 -> 96.00); the success fake is
unchanged. No fakes.py entry (the probe rewrites the state function, not the log). `--qa --no-sim` READY.
