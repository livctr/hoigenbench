# Scenarios

The benchmark has 100 scenarios, listed in [catalog.yaml](catalog.yaml), each weighted equally: the benchmark score
is the mean of the scenarios' rubric totals (0-100 each). A scenario is a folder `tasks/<id>/`:

| file | what |
|---|---|
| `task.yaml` | id, title, status, subject (SOMA-X body), initial pose, episode timing, scene (furniture + objects from the object library, placed in the world frame of [docs/CONTRACT.md](../docs/CONTRACT.md) section 3) |
| `text.md` | the scene and the motion/interaction description the model under test receives |
| `rubric.py` | `build_rubric() -> hoigenbench.rubric.Rubric`: events + items (motion / contact / manipulation) worth 100 points, scored on the episode log only |
| `source/` | the human-written spec the rubric was derived from |

Status: `implemented` (scene, text and rubric run end to end), `draft`, `stub` (an idea in the catalog).
Adding a scenario: copy [_template/](_template/), add any new object types to `hoigenbench/sim/objects/`, reuse the
shared rubric primitives in `hoigenbench/rubric/` (grasp predicates, events, strokes, fill height, ...), add it to
the catalog, and check it with `hgb scene <id> --render out/` and `hgb run <id> --policy null` + `hgb eval`
(doing nothing must score about 0).
