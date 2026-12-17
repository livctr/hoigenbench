# rice_to_pot (ADL-051): feasibility (2026-11-15; scoop rig + calibration)

## 1. Reach (source/reach.yaml)

Seated reach (hoigenbench/validation/seated_reach.py via taskcheck) of the 9 contacts the text implies: the left
fingertips under the lid's front lip and at the lip at 60 deg, the right pinch on the resting cup's handle inside the
canister, the scoop (three points of the rig's mouth-first sweep, the hand pinching the raised handle), the left index
along the rim of the cup held over the canister, the pour over the pot, and the fingers over the raised lid to close
it. Classes (taskcheck 2026-11-15, layout v2): all 9 A (lid_lip_L, lid_open60_L, cup_handle_R, scoop_start_R,
scoop_mid_R, scoop_end_R, level_L, pour_R, lid_close_L).

**Layout v2 (2026-11-15).** With layout v1 (canister on_table [-0.14, 0.22], 0.15 m tall, the pot at
x 0.12) the right hand's in-canister contacts were class D (cup handle, plunge, drag end) and C*. Probes
(ad-hoc contact lists against this task's furniture):
- canister 4-5 cm right and 6-8 cm nearer ([-0.10, 0.16] / [-0.09, 0.14]): the first rig's scoop pose B, but the resting handle
  and the second rig's plunge / drag-end pinches stayed D;
- the left hand at layout v1: handle D, scoop D, plunge C*, drag end C (no better);
- the rig's sweep mirrored to run toward the front-right corner (the canister is symmetric, so the rig's fill and
  LEVEL_N carry over), the hand pinching the raised handle 1 cm from its top: A / A / A at [-0.09, 0.14];
- the resting handle (4 cm under a 0.15 m rim) stayed D for a top pinch and an edge pinch; with the walls lowered to
  0.13 m it is B, 0.12 m B, 0.11 m A (the bed, the cup and the handle height are unchanged: only the walls).
Layout v2 therefore: canister on_table [-0.10, 0.14] and 0.11 m tall, cooktop and pot 3 cm further right (on_table
[0.27, 0.30], pot (0.15, 0.20)) so the canister keeps >= 2.4 cm from the cooktop at every start (dx <= 2 cm, yaw <=
15 deg). The settle (in the canister's frame) is the same bed: the cached settle's walls are 0.5 m tall whatever the
canister's height.

## 2. Mechanism rig: scoop, level, pour

Validation only, no body: the canister's floor and walls (interior 0.150 x 0.125 m), the 1000 rice stand-ins settled
(bed top 0.052 m, 1.02 mL of bed per sphere), the catalog measuring cup driven by an explicit PD wrench toward a moving
target (2000 N/m, 5 N m/rad, CAPPED at the stated force / 2 N m, plus its weight: a hand stand-in that cannot push
harder than the cap), a kinematic finger capsule (r 8 mm) for the strike-off, and the catalog saucepan (static).
Path: the cup turned mouth-sideways (85 deg, handle up), its lower lip pushed edge-first into the bed, dragged 7 cm
mouth-first, rolled upright inside the bed, lifted 3 cm over the rim, the finger swept across the rim plane, carried
to the pot, tilted 125 deg for 2.2 s, back upright.

Rig results (MuJoCo 4.0.1; rice_rig.py and rice_rig2.py, same canister, grains,
cup, pot and capped PD hand stand-in; counts = sphere centres inside the cup's interior, "heap" = centres above the rim
plane - r/4; geometric level count = V_rim 237 mL / bed volume per grain 1.00-1.02 mL = 233-236):

| run | path | in cup after drag / roll / lift | heap before strike-off | struck off | % of geometric | poured / out |
|---|---|---|---|---|---|---|
| rice_rig_pd | flat push of the base, 30 N | - / 11 / 11 | 0 | 11 | 5 % | 11 / 0 |
| rice_rig_side_f30 | sideways, 7 cm drag (short), 30 N | 164 / 144 / 144 | 1 | 144 | 62 % | 144 / 0 |
| rice_rig_n1300_f30 | same, 6.6 cm bed (1300 grains) | 172 / 152 / 152 | 1 | 152 | 65 % | 152 / 0 |
| rice2_push | sideways + push down while rocking +-12 deg at 3 Hz, 30 N | 54 / 44 / 44 | 0 | 44 | 19 % | 44 / 0 |
| rice2_pushN | same, narrow canister 0.125 x 0.105 (7.3 cm bed) | 40 / 37 / 37 | 0 | 37 | 15 % | 37 / 0 |
| rice2_deep | sideways, axis 1 cm under the surface, 6 cm drag from mid-bed | 83 / 74 / 55 | 2 | 56 | 24 % | 56 / 21 thrown |
| rice2_long | LONG sweep: from 8 cm along the diagonal, 11 cm drag, axis 1 cm under | 232 / 210 / 153 | 0 | 153 | 66 % | 153 / 58 thrown at the lift |
| rice2_longR | the same, the hand's target re-anchored on the cup before the lift | 232 / 210 / 209 | 1 | **209** | 90 % | 209 / 0 |
| rice2_longR2 | from 9 cm, 13 cm drag, roll 3 cm down, lift 1.5 s, 30 N | 244 / 224 / 224 | 10 | **221** | 95 % | 221 / 3 struck off |
| rice2_cal_s1 | longR2 path, bed seed 1 | 252 / 228 / 227 | 12 | **224** | 95 % | 224 / 3 |
| rice2_cal_s2 | longR2 path, bed seed 2 | 273 / 256 / 254 | 17 | **249** (9 left above the rim) | 105 % | 249 / 5 |
| rice2_cal_u10 | from 10 cm, 14 cm drag | 242 / 221 / 220 | 6 | **220** | 94 % | 220 / 0 |
| rice2_cal_f20 | longR2 path with a 20 N cap | 208 / 188 / 188 | 2 | 188 | 81 % | 188 / 0 |
| rice2_ref | REFERENCE: the cup on the floor, rice poured in from a column, struck off (no scoop) | - | 52 | 247 (4 above) | 106 % | - |

Findings:
- **A full cup needs a long, deep, mouth-first sweep.** The cup cannot be pushed down through the bed: at a 30 N cap
  its base stops ~2.5-3 cm under the surface (push + rocking gains 3.5 mm; a deeper or narrower bed is worse). What
  fills it is the mouth moving through the bed: the cup turned mouth-sideways (85 deg, handle up), its axis ~1 cm under
  the surface, swept 11-14 cm (commanded; it travels ~6-8 cm against the 30 N cap) along the canister's diagonal toward
  the rest corner, then rolled upright inside the bed and lifted out heaped. The first rig's 7 cm drag ran the mouth into the
  corner (62-65 %).
- **Calibration** (four heaped scoops, bed seeds 0 / 1 / 2, two start points): struck-off counts 221 / 224 / 249 /
  220, median **LEVEL_N = 222** (95 % of the geometric count; 90 % of the poured reference, which packs denser after a
  drop). Single-pass strike-offs leave 0-4 centres above the rim in 4 of 5 trials (HEAP_MAX 4). The finger stand-in is
  a kinematic capsule (r 8 mm) swept along the rim plane 1 mm over the rim.
- **Force:** every successful scoop used the full 30 N cap while dragging (the PD target leads the cup by 4-7 cm). With
  a 20 N cap the same path fills 188 = 85 % of LEVEL_N (exactly LEVEL_LO). A person's push on a measuring cup in
  rice is not sourced (estimate: 10-30 N); the rice stand-in (10 mm spheres, 3-4 grains between the cup and a wall)
  resists more than real rice (2 mm grains), so a body needs a firm push. Stated as the hard step.
- **Rig artefact fixed:** a PD target wound up 4-7 cm into the bed and released at the cap jolts the cup (120 m/s^2)
  and throws 30-60 grains at the lift (rice2_long); a hand does not do that, so the rig re-anchors the target before
  the lift (rice2_longR: 0 thrown).
- Pour: every struck-off cup poured completely into the pot at 125 deg (0 left in the cup, 0 missed the pot).
- Cost (single thread): 17-20 ms/step at rest, 50-55 ms/step while the cup digs; a 60 s episode ~15-25 min of CPU.

## 3. Physics notes and stand-ins

- Rice = rigid frictional spheres r 5 mm (friction 0.7 from milled rice's ~30-37 deg angle of repose, estimate;
  density 1450 kg/m3, 0.76 g each). Cost: 15-20 ms/step at rest, 35-50 ms/step while the cup digs (single thread,
  rig numbers); a 60 s episode costs ~15-25 min of CPU. Real grains are 2.5x finer and elongated; the 10 mm surface
  layer makes "level" coarser (one layer ~8 % of the cup: text.md adaptation 3).
- The cup's thin catalog walls (1.5 mm boxes) never let a sphere through at the rig's speeds (no "elsewhere" count
  while scooping).
- The canister is static (lidded_box: furniture-like, as the toy box of toys_in_lidded_bin); the pot is a free body (0.857 kg).
- Items no body has passed yet: every item after E1. The scoop is the hard part for a policy (the cup's lip must go
  in edge-first and be rolled upright inside the bed: a flat push of the cup's base into the bed jams at the 30 N cap,
  rice_rig_pd.json); the strike-off needs a fingertip moving along the rim plane within a few mm.
