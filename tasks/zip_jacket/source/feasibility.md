# zip_jacket (ADL-044): feasibility

2026-11-15, MuJoCo 4.0.1. Status pending_physics.

## 1. Reach (source/reach.yaml; taskcheck)

Contacts the text implies, at the official start (layout v2: the planned jacket lies sideways, its zipper running
across the table at y ~0.22, the box and the pin at the hem on the person's left (x -0.21), the top stop on the right
(x +0.20), all ~6 mm over the table top): the pin picked up by its end, the box held and the pin seated with the two
bottom ends lifted ~5 cm off the table (as people do to engage a separating zipper), the bottom held during the pull,
the slider's pull tab pinched at the start (lifted hem), the middle and the top of its travel. Classes: taskcheck's
(REACH_TABLE below).

Layout history (probes: ad-hoc contact lists against this task's furniture). v1 laid the jacket hem toward the person (the zipper running away from the person
from y 0.13 to 0.54):
- the slider at the collar (y 0.534) was C (46 deg trunk lean); at y 0.45, C (31 deg); at the middle (y 0.33) B;
- engaging the ends ON the table (6 mm up, 13 cm from its edge): the pin seated by the left hand D (16.6 mm short),
  the box held by the right hand D, by the left D; the pin picked up where it lies B;
- the same pinches with the ends lifted 5 cm (z 0.80): A for either hand (box_lift R / L, pin_seat_lift L / R), the
  bottom held lifted A, the slider at its lifted start A, a quarter up A.
So v2 turns the jacket sideways (the whole zipper within ~0.2 m of the midline at y 0.22) and the text says to lift
the bottom ends a little to engage them.

taskcheck 2026-11-15: pin_pick_L B, box_lift_R B,
pin_seat_lift_L A, hold_bottom_L A, slider_start_R B, slider_mid_R A, slider_top_R A. Not checked: the cloth panels'
folds (the planned builder), the forearm on the jacket (allowed by C3).

## 2. Mechanism rigs

None yet. What a 4.0.1 rig must show before this task can move to draft:
1. The front panels as cloth_graded rectangles (0.24 x 0.48 m, refined along the zipper edge) lying flat on the table,
   with a tooth chain (41 rigid links, ball joints) sewn to each edge: rests still next to the body (as a cloth towel rig).
2. The pin seating: a 15 mm x 3 mm pin pushed by a pinch through the slider's channel into the box's cavity by
   contact alone (no hook), with the box held by the other hand; the cavity's clearance and the cloth tape's
   compliance decide whether a 4 N pinch can do it.
3. The join (the planned mechanism): tooth pair k welded (MuJoCo equality, activated at run
   time) while the slider is above pair k and the pin is seated, released when the slider comes back below k; the
   slider itself is a free rigid body whose channel captures both chains by contact, so its running force comes from
   contact and friction, not from a scripted law. The rig must show the slider pulled to the top at a few N with the
   pin seated, the rows joined behind it, and nothing joined without the pin.
4. Cost: two graded panels (~400 vertices each) + 82 tooth links next to the body.

## 3. Physics notes

- Engine MuJoCo 4.0.1, standard solver (the deformable mode was not adopted); cloth_graded needs standard
  air (task.yaml physics: density 1.204, viscosity 1.81e-5).
- The tooth pitch is a modelling choice (1 cm, 41 pairs); real #5 teeth are ~2.5 mm. The rubric counts modelled pairs.
- The slider's pull tab is part of the planned slider (a hinged 20 x 10 mm plate); the reach declares the pinch on it.

## 4. Items no body has passed yet

All of them: the scene builds the table and chair only (the jacket and zipper are planned), so no policy can attempt
the task. The rubric is exercised by synthetic logs (fakes.py: success >= 95, 12 exploits; tests/test_rubric_zip_jacket.py).

## Zipper mechanism rig, stage 1 (2026-11-21; no body, no cloth panels yet)

Rig zip_rig.py (authoring rig, not released; runs zip_t2*, zip_sep_j*; MuJoCo 4.0.1, Newton, dt 0.5 ms, ~30 s
wall for 8 s). Two 41-link chains (1 cm pitch, 9 x 5 x 3 mm, 0.6 g, hinges z/y with weak tape springs; A and B never
collide with each other: interlocked rows are one 5 mm strip), links 0 fixed (box held + pin seated stand-in), rest
shape an open V to +-35 mm. Slider 16 x 15 x 4.5 mm (wider than the planned 10 mm: two 5.5 mm entry channels + wedge
+ walls), top plate + converging walls + wedge, pushed by a force-capped stand-in (contact with the slider only).
- The channel zips by contact: slider 0.012 -> 0.396 m in 6 s, 40/41 pairs within 5 mm (rubric JOIN_D) behind it,
  max pair distance behind 1.1 mm; running force median 0.65 N, p90 1.07, max 1.25 N (no panels; task.yaml's
  slider_drag_N 3 is an estimate: re-derive once the panels are sewn on). Initial V must open gently (<= ~30 deg at
  the mouth): a 100 deg mouth (zip_t1) lets the chains leave through the side walls and nothing joins.
- Join law (proposed): connect pair k (no snap: actual offset) once the slider has passed it and
  the channel brought the centres within 3 mm; 37 pairs captured. Separation test after release (0.02 N per link
  pulling the rows apart from link 10 up, rig-only xfrc): with the join 40/41 stay joined; without it 1/41 (the rows
  open fully). Without a pull the rows also stay together without the join (table friction), so only the pull test
  shows the join's role.
Next: a decision on the join; then the pin insertion through the slider into the box by contact (item 2), the
cloth panels sewn to the chains (cloth_graded edge vertices -> links), the pull-tab hinge and a Pinch on the tab,
then the a27_zip_jacket builder + logging (extra/zip_*_teeth) for the rubric.

## Join law with its acceptance conditions (2026-11-22; rig only, no body, no panels yet)

Rig zip_rig_c.py (authoring rig, not released; copy of stage 1's zip_rig.py; radian compiler; runs Zc_*, ~30-50 s
wall each). The join is ALLOWED as an object-internal connect under conditions, now all in the law:
pair k forms only if (1) BOTH links touched a slider geom (top / walls / wedge) while it passed (contact-tracked, not
inferred from distance) and their centres are within cap_d 3 mm, (2) the slider has passed k, (3) the pin is seated
(computed: |pin root x - seat x| <= seat_tol 2 mm), in sequence behind the slider (formation order logged), eased
(the connect takes the pair's actual offset: zero violation at activation, so no impulse on the slider or a hand),
never released; the slider moves only by the pusher's contact (the pull-tab stand-in).
- **Nominal + separation pull** (Zc_sep, 0.02 N per link pulling the rows apart after release): slider 0.012 -> 0.395 m,
  links touched by the channel 39 / 39, 37 pairs captured, order monotonic (k = 2 at 1.65 s ... k = 40), 40 / 41 pairs
  within 5 mm at the end. Same as stage 1's law-only run (zip_sep_j1: 37 captured, 40 / 41), so the extra conditions
  cost nothing. Drag median 0.65 N (stage 1) unchanged in kind.
- **Negative test 1, halves pressed together without the slider** (Zc_press: slider held at the bottom, rig xfrc
  0.01 N per link pressing the rows together): up to 29 pairs within 3 mm, **0 joins** (slider never passed them; only
  1 pair touched by the channel).
- **Negative test 2, pin not seated** (Zc_unseated: the pin chain 2 cm short of the box): seated = false, the slider
  runs 98 % of the way, **0 joins**. (Weak as a test: the 2 cm offset also keeps the pairs > 3 mm apart; a 2.5 mm
  offset would separate the seat gate from the distance gate.)
- Still to do for L1 (unchanged from stage 1): pin insertion through the slider into the box by contact,
  cloth_graded panels sewn to the links, a hinged pull tab driven by a Pinch, the a27_zip_jacket builder (law inside it,
  logging extra/zip_box_teeth / zip_pin_teeth and the rubric's Scene constants), slider_drag_N re-derived with panels;
  the model is a tooth-pair join.
