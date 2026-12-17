# Rubric: wring out a sponge and put it in the caddy (ADL-064, task wring_sponge), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-064 ("Pick up the sponge, squeeze out the excess
water over the sink, and place it upright in the caddy." Success: "Sponge wrung out and upright in the caddy."). Text:
../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_wring_sponge.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frame `sponge` (the flex's corner node: position only); contact
entities `sponge` (every contact with the flex, mapped by the flex's name), `caddy`, `table` (the sink counter incl.
the basin), `chair`, `floor`; `extra/sponge_verts` (105 vertices, world).

**Scene constants**: sponge `corners` (8 vertex indices), `faces` (+-x, +-y, +-z vertex index lists), `rest_volume`;
caddy `regions.interior.box_world`; `sink.basin.rim_polygon`.

**Derived signals**
- centre = mean of the vertices; `ratio` = volume of the corner hexahedron / rest volume; thickness axis = mean(+z face)
  - mean(-z face); `upright` = |axis_z| <= sin 30 deg (large faces within 30 deg of vertical).
- `over_basin` = centre xy inside the basin outline expanded by 3 cm; `in_caddy` = centre inside the caddy's interior box.
- `acting hand` (CHOICE 2) = the hand whose grasp on the sponge first holds 0.2 s (R if neither, or a tie); the other
  hand is the idle hand.
- `grasp` = the kit's grasped_by(acting hand, sponge) (thumb or palm opposing >= 2 long fingers).
- `touching_other` = the sponge touches any entity but hand links, either hand (0.01 N) (CHOICE 2).
- `carried in` (CHOICE 3) = a hand touched the sponge within 0.3 s before (or at) the frame its centre entered the
  caddy's basket, for that stay in the basket.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Hand up | the acting hand's wrist z > counter top (CHOICE 2) |
| E2 | A hand grasps the sponge | the acting hand's grasp held >= 0.2 s (CHOICE 2) |
| E3 | Sponge lifted | after E2: centre >= 3 cm over its start, not touching the sink, in the grasp |
| E4 | Wrung over the sink | after E3: ratio <= 0.65 with only hand links (either or both hands) on the sponge, over the basin, lifted, held 0.3 s (CHOICE 1, CHOICE 2) |
| E5 | Upright in the caddy | after E4: in_caddy and carried in (CHOICE 3), upright, touching the caddy, ratio >= 0.85, centre still 0.5 s |
| E6 | Released | after E5: no hand contact for 0.2 s, still in the caddy and upright |
| E7 | Hand home | after E6: the acting wrist within 5 cm / 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | phases in order | fraction of E1<E2<...<E7 (6 constraints) |
| M2 | 2 | stays seated | x p. kit check_seated |
| M3 | 3 | "the left hand stays resting on the lap" | Gate E3. kit idle hand of the OTHER hand (5 -> 15 cm, touching nothing) (CHOICE 2) |
| M4 | 3 | person-like time | ramp(acting hand's onset -> E7; 12 s -> 24 s) |
| M5 | 5 | plausible motion | x p. kit plausibility (sponge, caddy; the acting hand's reach) |
| M6 | 2 | "reaches down into the basin" | kit path ratio of the acting hand, onset -> E2 |
| M7 | 3 | "returns to the lap" | Gate E6. kit home of the acting hand |
| M8 | 2 | no pushing before the grasp | Gate E2. ramp(sponge centre travel before E2; 1 cm -> 5 cm) |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | held in a hand from lift to caddy | ramp(fraction of [E3, E5] in a grasp of either hand; 95 % -> 50 %) (CHOICE 2; was 8, the right hand) |
| C2 | 6 | person-like squeeze force | peak summed hand normal force (both hands) on the sponge during E4's squeeze (the run with ratio <= 0.75 around E4): ramp(200 N -> 400 N) |
| C3 | 6 | only the hands touch it; nothing else touched | x p. kit allowed contacts: hands -> sponge, caddy, sink (all faces: reaching into the basin); seated defaults (CHOICE 2; the idle hand is M3's) |
| C4 | 4 | "lets go" in the caddy | binary: E6 |
| C5 | 3 | set in "gently" | peak sponge-caddy force within 0.5 s of E5: ramp(5 N -> 15 N) |
| C6 | 3 | squeezed "once or a few times" | Gate E4. cycles (ratio < 0.75 then > 0.85): 1-3 -> 1, 4-5 -> 0.5, more -> 0 |
| C7 | 2 | the right hand (the text names it) does the job | Gate E2. binary: acting hand = R; manner, never gates (CHOICE 2, AUTHORING 14.1) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 7 | a hand picks it up | binary: E3 |
| X2 | 12 | **success (proxy)**: wrung out over the sink | binary: E4 |
| X3 | 14 | **success**: upright in the caddy at the end | binary at the last frame: in_caddy, upright, touching the caddy, no body link on it, carried in (CHOICE 3) |
| X4 | 6 | squeezed deep enough | Gate E4. ramp(min ratio of E4's squeeze; 0.50 -> 0.65) |
| X5 | 3 | kept over the sink while wet | Gate X1. ramp(fraction of [E3, E5] over the basin; 100 % -> 80 %) |
| X6 | 3 | end state | Gate X1. 1/3 each: ratio >= 0.90, in the caddy, hands off |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test). Hygiene x p (M2, M5, C3); M3, M7, M8, C6, X4-X6 gated on events doing nothing
  cannot fire.
- **The squeeze is re-checked from the vertices and the contacts** (CHOICE 1): E4 needs the compression while only
  right-hand links touch the sponge, lifted and over the basin. Pressing the sponge flat on the basin floor (fake
  `pressed_on_the_sink`) or squeezing it over the counter (`squeezed_over_the_counter`) never fires E4.
- E5 needs E4 (an unsqueezed sponge set in the caddy earns X3 at the end but not E5 / C4 chain items: fake
  `never_squeezed`); upright is read from the vertices (fake `laid_flat_in_caddy`).
- End states are read at the last frame (fake `knocked_out_after` loses X3).
- **Carried in, not tossed** (CHOICE 3, hole 7): E5 and X3 need a hand on the sponge within 0.3 s before its centre
  entered the basket (fake `tossed_in`: let go over the basin, flies in: no E5, X3 / C4 0, total 57.5).
- **Either hand** (CHOICE 2, AUTHORING 14.1): the mirrored success (`other_hand`: the left hand does everything) fires
  the whole chain and loses only C7 (96.2 vs 98.2).
- Manner (C2 force, C5 placement, C6 count, X4 depth, M8 push, M4 time, M3 left hand) never gates an event; each
  targeted fake loses only its own item.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Wrung (E4) | volume <= 65 %, 0.3 s | chosen | a firm squeeze (~42 N on this sponge's calibration); water not modelled |
| Squeeze depth X4 | 50 % full, 0 at 65 % | chosen | half the thickness = 60 N on the calibrated sponge |
| Sprung back (E5 / X6) | 85 % / 90 % | chosen | "relaxes the grip so it springs back" |
| Upright | 30 deg | chosen | |
| Squeeze force C2 | 200 N full, 0 at 400 N | estimate / chosen | 200 N ~ 40 % of a ~470 N power grip (Massy-Westropp et al. 2011 BMC Res Notes 4:127, men 20-39 47 kg, V-cit); people's wringing force not found |
| Placement force C5 | 5 N full, 0 at 15 N | chosen | the 60 g sponge weighs 0.6 N |
| Squeeze cycles C6 | 1-3 full | chosen | |
| Time band M4 | 12 s full, 0 at 24 s | estimate / chosen | a towel-wringing trial is limited to 10 s (Ishida et al. 2006 J Phys Ther Sci 18:43-47, V) |
| Over the basin | 3 cm margin; 100 % -> 80 % | chosen | |
| Grasp kept C1 | 95 % -> 50 % | chosen | |
| Carried in (E5 / X3) | a hand within 0.3 s before entry | chosen (CHOICE 3) | a release <= ~0.44 m above the basket (free fall 0.3 s) still counts; C5 rates the impact |
| Start gap | >= 5 mm to the basin's front wall | chosen (CHOICE 4) | AUTHORING 14 hole 6 |
| Push M8 | 1 cm full, 0 at 5 cm | chosen | as the template |
| Lift, hold, still, home, path, plausibility | kit defaults | chosen / placeholder | hoigenbench/taskkit/rubric.py |

Scene numbers: a4_sponge.py (YCB sponge 114 x 72 x 14 mm, Calli et al. 2015 Table 1, V; 60 g soggy, estimate; stiffness
calibrated to 60 N at 50 % compression (feasibility.md section 2), against an estimate from Rey & Vandamme
2013's wet cellulose sponge model); caddy footprint OXO 146 x 95 mm (V), height cut to 100 mm (estimate); roll-under
sink (hoigenbench/taskkit/scenes.py sink("roll_under")).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Pick up = a right-hand grasp across the sponge; pushing it first loses M8.
2. CHOICE 1: "squeeze out the excess water over the sink" = compression <= 65 % by the right hand alone, over the
   basin, lifted, 0.3 s (water is not modelled); depth scored by X4; 1-3 squeezes normal.
3. "Upright in the caddy" = centre in the basket, large faces within 30 deg of vertical, resting, released, sprung back.
4. The right hand acts (manner C7); the left stays on the lap (M3). Either hand may do the job (CHOICE 2).
5. "Gently" = <= 5 N at the placement.
6. Kept over the sink while wet (X5).
7. Return = the kit's home check.

CHOICE 2 (2026-11-14, rule (b) via AUTHORING 14.1): either hand.
- Old rule: E1, E2, E3, E6, E7 were the right hand's; E4 needed only right-hand links on the sponge; C1 (8) the right
  hand's grasp; C3 allowed only the right hand on the sponge; M3 judged the left hand.
- Evidence: the ADL row names no hand and the task is unimanual (bimanual False), and new tasks accept either
  hand (the hand-naming rule). The original fake `other_hand` (the left hand does everything)
  scored <= 15 with no E2-E4. A two-handed squeeze is also common, and the row only says "squeeze".
- New rule: the acting hand = the first to grasp the sponge (0.2 s); E1-E3 and E7 follow it; E4 accepts hand links of
  either or both hands (still nothing else on the sponge); E6 = no hand on it; C1 6 pts, either hand's grasp; C2 sums
  both hands; C3 allows both hands on the sponge, caddy and sink; M3 judges the other hand; M4-M7 the acting hand. New
  manner item C7 (2 pts, from C1's 8): the right hand the text names does the job; gated on E2, never gates.
- Probe: mirrored success 96.2 (all 7 events; C7 0), right-hand success 98.2.

CHOICE 3 (2026-11-14, AUTHORING 14 hole 7): carried into the caddy.
- Old rule: E5 / X3 read the sponge in the basket, upright, still; nothing asked that a hand brought it there, so a
  sponge let go over the basin that flew or bounced in paid X3 (14) and the chain.
- New rule: E5 and X3 also need a hand on the sponge within 0.3 s (chosen) before its centre entered the basket.
- Fake `tossed_in` (let go at the start of the carry, flies 1.3 s on its own into the basket): no E5, X3 / C4 0, total
  57.5. The dropped-in fake (released in the basket with a 25 N impact) still loses only C5.

CHOICE 4 (2026-11-14, AUTHORING 14 hole 6): the starts keep >= 5 mm from the basin's front wall.
- Old: s5 (+8 mm, -18 mm, +18.4 deg) put the yawed sponge's corner 10.2 mm inside the wall (taskcheck --starts FAIL);
  h2 touched it (0.3 mm).
- New: each replaced by the first later draw of its own stream with a >= 5 mm gap (perturbation.yaml header):
  s5 <- (-18 mm, +14 mm, -10.4 deg), h2 <- (-11 mm, -7 mm, +6.7 deg). The other 14 starts are unchanged.
- Stored runs: none (no policy has run this task), so nothing is re-scored.

Task v2 change (2026-11-24, rule (a)): LAYOUT only, no item changed.
- Old: sponge start [0.06, 0.15, 0.62], near edge 24 mm from the basin's inner front wall.
- New: [0.06, 0.21, 0.62] (84 mm from the wall); text.md "about 8 cm behind the basin's front wall". Task version 2.
- Evidence: no hand pose picks it up at the old spot (pinch wrist on the rim: IK 21.5 mm off with the table keep-out,
  thumb base -14 mm in the wall without; thumb-far 193 mm off; nudge / shifted pinch land on the sponge in sim).
- Goal and demand unchanged: same pinch from above on the floor of the same 12 cm basin, same squeeze, same caddy.
  No stored run scored beyond E1 (best 1.57), so nothing to re-score. Perturbed starts are offsets: unchanged.

## 7. Lessons applied and the fakes

Feasibility first (reach.yaml: the first placement 21 cm onto the basin floor was class D for a pinch from above and
for a power grasp anywhere on the floor; at 15 cm the pinch is class A); every event gated on its action; thresholds
labelled; manner separate from the chain; 8 + 8 starts. Fakes: pressed on the sink, squeezed over the counter, never
squeezed, laid flat in the caddy, left on the counter, tossed in (CHOICE 3), knocked out after placing; manner: shallow
squeeze (X4), crushing squeeze (C2), many squeezes (C6), dropped in (C5), pushed first (M8), slow (M4), no return
(M7), left hand wanders (M3), the other hand does the job (C7 only, CHOICE 2).

## 8. Feasibility status

No policy has attempted the task. Kinematically reachable (A / B). The sponge's mechanics are calibrated (load rig)
but no hand has squeezed it yet: whether the v3 hand's fist reaches 35-50 % compression with the grip channels, and
whether the light flex holds still in the caddy when released, are open. Every item after E1 is unpassed.
