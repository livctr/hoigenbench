# Rubric: close the shower curtain (ADL-040, task close_shower_curtain), draft, pending_physics

2026-11-14. Source row ADL-040 ("Grasp the leading edge, slide the curtain across the rod to the far wall,
and tuck the bottom hem inside the tub." Success: "Curtain spans the tub with its hem inside the tub."). Text
../text.md, code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_close_shower_curtain.py.
100 = Motion 25 + Contact 30 + Manipulation 45.

v3 (2026-12-03; this file brought in line with rubric.py v3, doc only): the rod
is 3 cm inside the front wall's inner face, so the liner hangs inside the tub from the start; the tuck is dropped. E4 / X2 read
the end state: the hem inside the tub after the draw, and (X2) still at the end.

## 0. Primitives

Logged: links; contacts (body links, `curtain` (flex), rings, `rod`, `tub`, `floor`); `extra/curtain_verts`.
Constants: curtain grid [31, 31], landmarks `lead` (leading-edge column), `hem` (bottom row); `tub`: far_wall_x,
inner_x, inner_y (inner face of the front wall), back_y, rim_z, cover_polygon_xz (the long side from the rim to
1.9 m), cover_y (the depth band of curtain counted as covering).

Derived: lead_x (mean x of the lead column); hem_in = fraction of hem vertices inside the tub (y between inner_y and
back_y, below the rim, between the end walls); coverage of cover_polygon_xz (cloth.coverage, x-z plane, every 0.25 s);
holds (pinch / gather); hold at the lead (contact point within 10 cm of the lead column).

| ID | Event | Definition |
|---|---|---|
| E1 | Movement onset | a wrist > 5 cm/s for 0.1 s |
| E2 | Curtain held | a hand holds it >= 0.2 s |
| E3 | Drawn across the tub | after E2, with >= 70 % of the lead's travel done while held: lead_x within 10 cm of the far wall and coverage >= 90 % |
| E4 | Hem inside the tub | from E3 on (E3 <= E4): hem_in >= 80 % (kept inside while drawn or pushed in; v2's "not inside at E3" and hand-on-the-lower-curtain terms dropped, v3) |
| E5 | Released, spanning | after E3 (and after E4 if it fired): spans, no hand for 0.5 s, still (not chained on the hem) |
| E6 | Hands home | after E5 |

## 1-3. Items

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | Order | fraction of E1<=E2, E2<E3, E3<=E4, E4<E5, E5<E6 |
| M2 | 4 | Stays standing in place | x p, check_standing |
| M3 | 4 | Person-like time | gate E5. ramp(E1 -> E5; 15 -> 35 s) |
| M4 | 5 | Plausible motion | x p, check_plausibility |
| M5 | 2 | Smooth reach | gate E2. LDLJ of the first hand's reach (placeholder) |
| M6 | 5 | Hands return | gate E5. mean check_home(R, L) |
| C1 | 10 | "Grasp the leading edge" | gate E2. binary: a hold at the lead >= 0.2 s |
| C2 | 6 | Light pull | gate E2. ramp(peak hand force on curtain and rings; 20 -> 40 N) |
| C3 | 6 | Only hands touch curtain, rod, rim top | x p, allowed contacts |
| C4 | 8 | The hands let go of the drawn curtain | gate E3. E5 |
| X1 | 15 | "Slide the curtain across the rod to the far wall" | E3 |
| X2 | 15 | "The bottom hem hangs inside the tub along its length" | binary: E4 AND hem_in >= 80 % at the last frame (v3) |
| X3 | 15 | Spans the tub with its hem inside (success; end state) | gate E3. mean at the last frame: coverage ramp(70 -> 90 %); lead at the far wall; hem inside; released |

## 4. Gating and anti-exploit

- Doing nothing: 0. Drawing needs a hold (E3 after E2); pushing the curtain along with open hands or a curtain that
  moves alone earns ~2.5 (fakes `push_no_grasp`, `teleport`).
- v3: the hem is checked only once the curtain spans the tub (E4 needs E3), so X2 cannot pass without the draw. A hem left
  outside the rim (edge drawn outside the rim line) costs X2 and X3's hem quarter (fake `hem_out`: 76.75); a hem pulled out
  after the draw costs X2 (fake `hem_pulled_out`: 81.25). Note: with the v3 rod the hem lies inside from t 0, so X2 is
  near-automatic once E3 fires.
- Stopping 30 cm short earns no outcome (fake `stops_short`: 24.0).
- Manner never gates: hard pull loses C2 only; slow loses M3 only.

## 5. Thresholds

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Curtain 1.83 x 1.83 m, 12 rings, 340 g | | derived | 72 x 72 in, 12 grommets on 6 in centres (Bradley 9537-727200, V); PEVA ~102 g/m^2 (LiBa listing, derived, V) |
| Rod 1.98 m; tub 1.52 x 0.76 m, rim 0.38 m | | derived / estimate | rod at 78 in (Moen example, V); tub 60 x 30 in, 15 in rim (estimate, U) |
| Lead hold <= 10 cm; far wall <= 10 cm | | chosen | |
| Hem inside >= 80 % | | chosen | "tuck the hem inside"; the corners near the walls may stay out |
| Coverage >= 90 % (X3 ramp from 70 %) | | chosen | "spans the tub" |
| Pull full <= 20 N, 0 at 40 N | | chosen | ring drag ~0.5 N each (estimate) |
| Time full <= 15 s, 0 at 35 s | | chosen | ~5-10 s for a person (estimate) |
| Release 0.5 s, settled, home | | chosen | as the other cloth tasks |

## 6. Assumptions

The text's list: 1 grasp the leading edge; 2 to the far wall; 3 the hem hangs inside after the draw and at the end (any manner, >= 80 % inside; v3); 4 spans; 5 the
handover is free; 6 end state; 7 return.

## 7. Fakes (all pass)

v3: hem_out (76.75: X2, X3's hem quarter), hem_pulled_out (81.25: X2 = 0), stops_short (24.0), push_no_grasp (2.5), teleport (2.5), never_release (72.25: C4 = 0), hard_pull (C2
only), slow (M3 only), no_return. Do-nothing 0; synthetic success 100.

## 8. Feasibility status

Nothing passed. The hem tuck needs the standing body to bend to rim height (source/feasibility.md section 1): likely
infeasible for the current standing option.

## 9. Changes after review

1. E4 (tuck) was met by the drawing hand still on the lead while the hem swung in during the draw. Now the hem must
   not be inside at E3, and a hand must touch the LOWER curtain afterwards (fake `hem_swung_in`: X2 = 0).
2. The tuck is outside today's standing body (lowest hand ~0.51-0.55 m; the rim is 0.38 m), and release, return
   and time hung on it (no_tuck lost 46). Now E5 (released) follows E3, so a run without the tuck loses only the tuck
   items (no_tuck: 76.8).
3. E3 needs >= 70 % of the lead's travel while held (as close_curtains).
4. Kit: cloth.gather now needs opposition.
