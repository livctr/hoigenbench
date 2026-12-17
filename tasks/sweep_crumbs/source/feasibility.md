# sweep_crumbs feasibility (ADL-062)

2026-11-15, MuJoCo 4.0.1; layout v3 (2026-11-15). Scene: drink_water's table and chair; the
debris_patch (20 crumbs, 8 x 8 x 5 mm, 0.25 g, mu 0.5) over 0.20 x 0.12 m at (0.235, 0.245); a17_hand_brush at
(0.47, 0.22) yaw -90; a17_dustpan at (0.0, 0.245) yaw 90 (lip toward the crumbs at x 0.08); the trash_bin (wall 0.02)
at (-0.50, -0.25) on the floor.

## 1. Reach (source/reach.yaml; hgb taskcheck; reach probes of layouts v1-v3)

Layout v1 (crumbs at x -0.15..0.15, pan lip at x -0.19, the brush's in-line handle pointing at the person) put
the brush hand at the table's front edge (y 0.02-0.08) left of the midline at the stroke end: class D. Layout v3 moves
the crumbs right of the midline and the pan's lip to x 0.08, and the brush is turned ~30 deg while sweeping (its
handle toward the person's right-front, as people commonly angle a hand brush; the grip point is 0.15 m along the
handle, (+0.075, -0.13) from the block's centre). Probed classes (v3; t = the handle axis):

| contact | hand, kind | point (m) | class |
|---|---|---|---|
| brush handle at rest | R, power | (0.47, 0.07, 0.792) | A |
| pan handle at rest | L, power | (-0.14, 0.245, 0.775) | B |
| stroke start, rows y 0.215 / 0.245 / 0.275 (block centre x 0.395) | R, power, 30 deg | (0.47, 0.085 / 0.115 / 0.145) | A / A / B |
| stroke end at the lip, same rows (block centre x 0.018) | R, power, 30 deg | (0.093, 0.085 / 0.115 / 0.145) | B / A / A |
| pan over the trash (handle toward the person) | L, power | (-0.55, -0.12, 0.66) | A (v1 probe) |

The required contacts in source/reach.yaml are re-classified by taskcheck (taskcheck_starts output). A 45 deg brush
reached as well (A at the stroke end) but deflects the crumbs (section 2) and is not the layout's basis.

## 2. Mechanisms: sweeping rig (v1; v3: brush yaw 30 / 45 deg)

The pan kinematic (the holding hand's stand-in), the brush driven by xfrc (300 N/m capped at 10 N in the plane, a 1 N
press, the push applied at the bristles, attitude PD in the inertial frame), four straight strokes toward the lip.
- v1 (in-line brush): **15 of 20 crumbs into the pan** (4 left near the table's front edge, 1 flung to the floor);
  carried lip-up 10 deg out past the table edge to the trash and tipped 70 deg: **15 of 15 into the bin**.
- v3 (brush turned 30 deg, rows at the patch centre and +-3 cm): **12 of 20 into the pan, 11 of 12 then into the
  bin** (1 elsewhere); 8 left on the table at y 0.07-0.13, just in front of the pan's front corner. Two causes: the
  crumbs drift 5-7 cm toward the front along the angled face over a stroke, and the rigid block stops when its far
  end meets the pan's 2 mm floor edge, so its near end never passes the lip (real bristles bend over it). A person
  adds strokes or aims them slightly back; the rig's four straight strokes do not.
- v2 (brush turned 45 deg): 5 of 20 into the pan: the stroke runs 45 deg off the face's normal, more than the
  bristles' friction angle (atan 0.8 = 39 deg), so the crumbs slide along the face toward the person.
Rig history (v1): a 3 N cap could not slide the brush (friction); a push at the COM rolled the narrow brush over; the
bin's 6 mm floor let falling crumbs tunnel (wall 0.02 fixed it); a pan driven through the table edge stripped the
crumbs.

## 3. Physics notes

Crumbs are rigid frictional particles; a crumb pushed along the table loads the brush with ~1-3 mN, so the rubric's
crumb contacts use a 1e-3 N threshold (the logger's record floor). The bristles do not bend: crumbs can climb the
pan's 2 mm lip only when pushed over it (strokes must end past the lip).

## 4. Items no body has passed yet

All of them. The open physics point: with four straight strokes the rig leaves 8 of 20 crumbs (section 2); a
policy needs extra or angled strokes to clear the table (E3).
