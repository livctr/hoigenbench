# sweep_floor: feasibility (DRAFT)

## 1. Reach (descriptive sphere screen)

Heels at (0, -0.55): shoulders at (+-0.158, -0.457, 1.385). The broom handle (leaning on the right wall) at 0.95-1.0 m:
r = 0.56 m from the right shoulder (A edge). The dustpan's handle top (0.92 m, beside the left foot): r = 0.53 m from
the left shoulder (A). The bin's rim (0.45 m high at the front left, 0.85 m ahead of the heels): with the dustpan held at
its handle top the pan reaches the rim at an arm's forward-down reach (B-C, the pan hangs 0.9 m below the hand: the
long handle does the reaching). The debris patch (0.3-0.7 m ahead of the heels) is in the broom's reach (head 1.35 m
from the hand).

## 1b. The emptying step (CHOICE SF-1; rule (a))

The standing IK (hoigenbench/validation/standing_tasks.py ReachChecker, left hand, heels (0, -0.55)). The dustpan is held with its open side toward
the body's midline (+x) and tipped lip-down about its lip edge; targets: the handle top where the dustpan stands (wrap),
the tip start (the pan's bottom 5 cm above the rim, the hand on the handle G above the pan's bottom; wrap) and the tip
end (wrist position after the tilt).

| layout | handle top | tip start | tip end |
|---|---|---|---|
| original: bin 0.45 m at (-0.42, 0.38), grip at the handle top (G 0.92) | D (6.4 / 4.2 mm, dustpan at (-0.30, -0.35)) | D (281 mm short) | D (475 mm) |
| new: bin 0.65 m at (-0.43, 0.03), dustpan (-0.30, -0.32), G 0.45, pan 5 cm toward the near wall, 60 deg | A | B (trunk 0.7 mm, COM +22 mm) | B |
| same, 45 deg | A | B | A |
| a 0.45 m bin beside the foot with G 0.65 (60 deg) | D (dustpan at (-0.30, -0.48)) | A | D (75 mm) |

Tip rig (standalone, the pan mocap-driven to test the
mechanism only): the task's 30 crumbs in the rigid pan, tipped about the lip over the new bin, land in the bin 30/30 at
45 deg (1.5 s) and 60 deg (1 s) with the lip 8 cm inside the far wall (pan 5 cm toward the near wall), 28/30 with it
3 cm nearer, 4/30 with the pan centred (the crumbs fly over the far wall). Bin wall / floor 2 cm (chosen): with the original
6 mm floor a crumb falling 0.7 m tunnelled through it in the rig. Tilts below ~31 deg (atan of the pan's mu 0.6) do not
empty the pan. So the step is feasible from the static stance, with the grip slid to about mid-handle and the pan held
well inside the bin; the time and tilt are the policy's.

## 2. Scene physics (hgb taskcheck)

Builds; audit clean; the broom (leaning; since task v3, it rests ON THE RIGHT WALL at 8.0 deg, walls-broom
~0.12 N, clear of the body: before v3 the settle threw it onto the right forearm) and the dustpan (standing on its pan) rest still for 3 s; the 30 pieces are
frictional (condim 3, mu 0.5) and settle on the floor. Not yet rigged: how a rigid head moves crumbs (whether they
jam under the head's edge), and the dustpan's lip height (2 mm pan plate) against crumbs 5 mm tall.

**v2 (2026-11-25; source/rubric.md s.12):** the lip is now rigged, body-free. The built plate was 3 mm with a square edge, not 2 mm: 0-4 of 30 pieces entered. With the v2 feathered strip
(30 mm deep, 0.5 mm front edge) 30 / 30 enter on a vertical head; 0 / 30 when the head leans back toward the hands
(it traps the pieces). On a level lift 17-18 of 30 stay. The left toes reach y -0.30 in the lane. No body run yet.

## 3. Physics notes and risks

- Rigid bristles (stand-in); real bristles flex over crumbs and into gaps.
- Granular cost: 30 frictional bodies are cheap; finer debris would need many more.
- A two-handed long tool with the stance: the broom's reaction forces are small (sweeping 10-40 N at the head, U).

## 4. Items no body has passed yet

All. Most at risk: piling with a rigid head (X1), getting the pile over the pan's lip (X2), tipping the pan into the bin
from a static stance (X4), leaning the broom back so it stays (X5).

**v4 (2026-11-25):** task.yaml body now declares `balance: v2` (every standing task since 2026-11-14; it was
missing: v1 has no stance_ref). The weight-bearing ankle opt-in (`ankle: wb, ankle_ff: on`) was not added: adaptation 2 removes the
crouch and every hand contact is >= 0.75 m up; a `Bend(30, 20)` probe keeps the stance here with the present ankle. Revisit with a measured ankle-limited contact.
