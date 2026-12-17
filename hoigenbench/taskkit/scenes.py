"""Scene templates for new tasks: the task.yaml blocks (posture, initial pose, body, physics,
furniture) of the five postures the 100 ADLs need, with sourced heights.

    from hoigenbench.taskkit import scenes
    blk = scenes.seated_table()                       # drink_water's table and chair, seated, body v3
    blk = scenes.counter(height=0.91)                 # standing at a kitchen counter
    print(scenes.task_yaml("my_task", "ADL-0xx", "Title", scenes.counter(), objects=[...]))

Every template returns {posture, initial_pose, [initial_pose_args], body, physics, scene: {furniture, objects: []}}.
Furniture builders: table / chair (hoigenbench/sim/objects/furniture.py), counter / sink_counter / bed
(hoigenbench/sim/objects/taskkit_furniture.py: dimensions, sources and the frame convention in its docstring).

Standing: body {preset: v3, stance: standing} (sway off, as in the standing studies), initial pose "standing" with the
heels' midpoint at feet_xy (hoigenbench/sim/stance.py; default (0, -0.30): toes ~7.5 cm behind the counter edge).
Standing reach, balance and grasp are measured in hoigenbench/validation/standing_tasks.py: check them
before relying on a standing reach. The counter / sink work surface is named "table" (entity and constants["table"]),
as SB's counter and the skills' scene model expect.
"""
from __future__ import annotations

import copy

import yaml

# ---- heights and sizes (m) with their status; the builders' docstrings carry the full citations ---------------------
HEIGHTS = {
    "dining_table": (0.74, "drink_water's table (29 in; dining tables 28-30 in, U)"),
    "chair_seat": (0.40, "drink_water v2 seat: the SMPL-X neutral's popliteal height 42.5 cm with seated soft tissue"),
    "kitchen_counter": (0.91, "36 in, NKBA Kitchen Planning Guidelines via secondary sources (V-cit)"),
    "counter_depth": (0.61, "24 in base cabinet + countertop (V-cit)"),
    "toe_kick": ((0.10, 0.075), "3.5-4 in high, 2-3 in deep (V-cit; sources differ)"),
    "vanity": (0.864, "34 in: 2010 ADA Standards 606.3 lavatory maximum (Access Board guide, V-cit); vanities 32-36 in (U)"),
    "roll_under_sink": (0.74, "a seated roll-under sink at the dining-table height (validation/seated_reach.py's "
                              "sink_counter; ADA 606.3 allows <= 34 in with 27 in knee clearance)"),
    "bed": (0.55, "chosen inside the 16-25 in floor-to-mattress-top range (woodbin.com 16-24 in; retailers 16-25 in, "
                  "typical 24-25 in; V-cit)"),
    "coffee_table": (0.45, "a coffee table is ~0.45 m (tv_remote rubric.md assumption 10; U)"),
}

SEATED_BODY = {"preset": "v3"}
STANDING_BODY = {"preset": "v3", "stance": "standing"}   # sway off, as SB's standing studies (validation/standing_tasks.py)
FEET_XY = (0.0, -0.30)       # chosen: heels 0.30 m behind the counter edge, toes ~7.5 cm behind it (toe kick)
PHYSICS = {"noslip_iterations": 10}                  # contact v3 needs the noslip pass (scene.py refuses otherwise)
PHYSICS_PARTICLES = {"noslip_iterations": 10, "iterations": 300}   # drink_water's header: particles need CG 300

TABLE = {"name": "table", "type": "table", "params": {"width": 1.2, "depth": 0.8, "height": 0.74, "top_thickness": 0.03,
                                                     "support_friction": True}}
# support_friction: the sourced object-on-support friction (contact_model.SUPPORT_FRICTION): ON for every task after drink_water / tv_remote (2026-11-14); those two keep mu 1
CHAIR = {"name": "chair", "type": "chair", "params": {"seat_height": 0.40, "seat_depth": 0.45, "seat_width": 0.46,
                                                     "back": True}, "pos": [0.0, -0.32, 0.0]}


def _blk(posture, pose, body, furniture, particles=False, pose_args=None) -> dict:
    out = {"posture": posture, "initial_pose": pose, "body": copy.deepcopy(body),
           "physics": copy.deepcopy(PHYSICS_PARTICLES if particles else PHYSICS),
           "scene": {"furniture": copy.deepcopy(furniture), "objects": []}}
    if pose_args:
        out["initial_pose_args"] = copy.deepcopy(pose_args)
    return out


def seated_table(particles: bool = False, table_height: float = 0.74) -> dict:
    """drink_water's seated scene: the 1.2 x 0.8 m table (top 0.74 m), the chair at y = -0.32 (seat 0.40 m), hands on
    the thighs. Objects go on the table with `on_table: [x, y]` (reachable: 0.15-0.30 m onto the table, within
    ~0.65 m of the shoulder; the right shoulder is at (0.158, -0.382, 1.007))."""
    t = copy.deepcopy(TABLE)
    t["params"]["height"] = float(table_height)
    return _blk("seated", "seated_hands_under_table", SEATED_BODY, [t, CHAIR], particles)


def counter(height: float = 0.91, depth: float = 0.61, width: float = 1.2, feet_xy=FEET_XY,
            particles: bool = False) -> dict:
    """Standing at a kitchen counter (front edge at y = 0, top 0.91 m, toe kick 0.10 x 0.075 m). Its work surface is
    constants["table"], so objects use `on_table: [x, y]` as on the seated table."""
    c = {"name": "table", "type": "counter", "params": {"width": width, "depth": depth, "height": height,
                                                        "support_friction": True},
         "pos": [0.0, 0.0, 0.0]}
    return _blk("standing", "standing", STANDING_BODY, [c], particles, {"feet_xy": list(feet_xy)})


def sink(kind: str = "kitchen", basin=(-0.25, 0.25, 0.08, 0.48), basin_depth: float = 0.20, feet_xy=FEET_XY,
         particles: bool = False) -> dict:
    """A counter with a basin. kind: "kitchen" (standing, 0.91 m), "vanity" (standing, 0.864 m: ADA 606.3), or
    "roll_under" (seated at 0.74 m with drink_water's chair: a seated relocation). The faucet is a separate item (the
    fixtures `lever` variant faucet). constants["sink"]["basin"] gives the basin's interior box (entity "table")."""
    h = {"kitchen": 0.91, "vanity": 0.864, "roll_under": 0.74}[kind]
    s = {"name": "table", "type": "sink_counter", "pos": [0.0, 0.0, 0.0],
         "params": {"width": 1.2, "depth": 0.61, "height": h, "basin": list(basin), "basin_depth": basin_depth,
                    "support_friction": True}}
    if kind == "roll_under":                          # open below; a 0.12 m basin keeps its bottom (0.62 m) over the
        s["params"].update({"cabinet": False, "basin_depth": min(basin_depth, 0.12)})   # seated thighs (0.589 m)
        return _blk("seated", "seated_hands_under_table", SEATED_BODY, [s, CHAIR], particles)
    return _blk("standing", "standing", STANDING_BODY, [s], particles, {"feet_xy": list(feet_xy)})


def bed(height: float = 0.55, width: float = 0.99, length: float = 1.91, front_y: float = 0.0, feet_xy=FEET_XY) -> dict:
    """Standing beside a bed: the bed's long side at y = front_y facing the subject, the mattress top 0.55 m (rigid
    box: a stand-in for a mattress). Bedding / pillows go on top with `pos` (z = height)."""
    b = {"name": "bed", "type": "bed", "pos": [0.0, float(front_y), 0.0],
         "params": {"height": height, "width": width, "length": length}}
    return _blk("standing", "standing", STANDING_BODY, [b], False, {"feet_xy": list(feet_xy)})


def floor(feet_xy=FEET_XY) -> dict:
    """Standing on an empty floor (whole-body / floor tasks): objects at `pos: [x, y, 0]`. Floor pickups need a squat or
    stoop the standing body does not have yet: write them pending_physics or adapt."""
    return _blk("standing", "standing", STANDING_BODY, [], False, {"feet_xy": list(feet_xy)})


TEMPLATES = {"seated_table": seated_table, "counter": counter, "sink": sink, "bed": bed, "floor": floor}


def task_yaml(slug: str, adl_id: str, title: str, block: dict, objects: list | None = None, duration_s: float = 30.0,
              tags: list | None = None, status: str = "draft") -> str:
    """A complete task.yaml text from a template block (header comment, the kit's keys, the scene)."""
    spec = {
        "id": slug, "adl_id": adl_id, "title": title, "status": status, "version": 1,
        "posture": block["posture"], "tags": list(tags or [block["posture"]]),
        "text": "text.md", "rubric": "rubric.py",
        "sources": ["../adl_library.csv", "source/rubric.md", "source/perturbation.yaml", "source/feasibility.md"],
        "subject": {"set": "smplx", "version": "v1_1", "id": "neutral"},
        "initial_pose": block["initial_pose"], "body": block["body"],
    }
    if "initial_pose_args" in block:
        spec["initial_pose_args"] = block["initial_pose_args"]
    spec["episode"] = {"duration_s": float(duration_s), "settle_s": 1.0, "control_hz": 60, "sim_dt": 0.002}
    spec["physics"] = block["physics"]
    scene = copy.deepcopy(block["scene"])
    scene["objects"] = list(objects or [])
    spec["scene"] = scene
    head = (f"# Benchmark scenario {adl_id} (tasks/adl_library.csv). Format: docs/AUTHORING.md section 4.\n"
            f"# Template: hoigenbench.taskkit.scenes ({block['posture']}). Every number sourced in the builders or in "
            f"source/feasibility.md.\n")
    return head + yaml.safe_dump(spec, sort_keys=False, default_flow_style=None, width=118)
