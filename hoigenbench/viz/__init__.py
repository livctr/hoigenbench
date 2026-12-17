"""Seeing that the body is simulated accurately: a live MuJoCo viewer (`hgb view`, viz/live.py) and a replay page
(viz/replay.py records bundles, viz/viewer/index.html plays them), both driven by the scenario registry in
viz/scenarios.py on top of viz/world.py (scene, real actuators, the env's physics step, accuracy metrics).

This module stays light (no mujoco import): the CLI builds its `view` parser from it.
"""
from __future__ import annotations

import argparse

# task.yaml `body:` keys the tools pass through (hoigenbench.sim.body.body_options + scene's hand/pads/limits).
# Values are validated by build_scene, so options other workstreams add later work without a change here.
BODY_KEYS = ("colliders", "contact", "selfcol", "limits", "hand", "pads", "dynamics")

# The subject `hgb view` shows by default (2026-11-13: the stock SMPL-X neutral body at betas 0, on
# body preset v3), and the one it falls back to when the SMPL-X model files and generated outputs are absent
# (hoigenbench.sim.smplx_body raises FileNotFoundError): the vendored SOMA-X subject.
VIEW_SUBJECT = {"set": "smplx", "version": "v1_1", "id": "neutral"}
FALLBACK_SUBJECT = {"set": "clinicians", "version": "v2", "id": "c000"}
VIEW_PRESET = "v3"


def parse_subject(text: str | None) -> dict | None:
    """`--subject set/version/id` (e.g. smplx/v1_1/neutral, clinicians/v2/c000) -> a task.yaml `subject:` dict."""
    if not text:
        return None
    parts = [p for p in str(text).strip().split("/") if p]
    if len(parts) != 3:
        raise ValueError(f"--subject expects set/version/id (e.g. smplx/v1_1/neutral), got {text!r}")
    return dict(zip(("set", "version", "id"), parts))


def subject_label(subject: dict | None) -> str:
    s = subject or {}
    return "/".join(str(s.get(k, "?")) for k in ("set", "version", "id"))


def presets() -> dict[str, dict[str, str]]:
    """The named bodies (--preset): hoigenbench.sim.body.BODY_PRESETS (v2 = drink_water's body, v3 =
    docs/CONTRACT.md section 10.5). Imported lazily: sim.body pulls numpy (no mujoco)."""
    from ..sim.body import BODY_PRESETS
    return BODY_PRESETS


SCENARIO_NAMES = ("rom", "fist", "thumb_across", "hand_on_chest", "arms_crossed", "cylinder_hold", "pad_press",
                  "seated_settle")

VIEW_HELP = """\
Live, interactive MuJoCo viewer of the simulated human, seated on drink_water's chair, driven by the real PD actuators
and the benchmark's physics step (hoigenbench.sim.env.physics_step) in real time. Default body: the SMPL-X neutral
subject (smplx/v1_1/neutral) on body preset v3; without the SMPL-X model files it falls back to the vendored SOMA-X
subject clinicians/v2/c000 and says so (--subject / --preset / --body choose others).

scenarios (--scenario, or cycle them in the viewer):
  rom            sweep each right-arm and right-hand joint to and past its limits in turn
  fist           full-effort fist: fingers into the palm, thumb over them
  thumb_across   thumb tip to the base of the little finger, pushed at full effort
  hand_on_chest  right palm pressed onto the chest
  arms_crossed   each palm on the opposite upper arm
  cylinder_hold  a 68 mm, 400 g cylinder in a power grasp, lifted off a shelf and held
  pad_press      index fingertip pad pressing a block with rising force
  seated_settle  the body dropped 6 cm onto the chair

keys (scenario controls):
  space          pause / resume the physics
  right / left   next / previous scenario
  1 .. 8         jump to scenario 1..8 (the order above)
  backspace      restart the current scenario
  up / down      contact-force arrows longer / shorter (x2)
  V              toggle the camera between the right hand and the whole body
keys and mouse (MuJoCo's own):
  double-click   select a body; ctrl + right-drag pushes it (force), ctrl + left-drag twists it (torque)
  left / right drag, scroll   rotate / move / zoom the camera
  C / F          contact points / contact-force arrows (on by default)
  T              transparent bodies (see penetration);  H  convex hulls;  J  joints;  F1  MuJoCo help
  Tab / shift+Tab   hide / show the side panels

The terminal prints one line per simulated second: max self-penetration (checked pairs; growth of excluded pairs),
max joint-limit excess, contact counts. The same numbers are overlaid in the viewer.
"""


def parse_body_args(items: list[str] | None, preset: str | None = None) -> dict:
    """`--body key=value[,key=value]` (repeatable) and `--preset v2|v3` -> a task.yaml `body:` override dict: the
    preset's keys (every body key, so the task's own body block does not leak through), then --body on top."""
    out = dict(presets()[preset]) if preset else {}
    for it in items or []:
        for kv in str(it).split(","):
            kv = kv.strip()
            if not kv:
                continue
            if "=" not in kv:
                raise ValueError(f"--body expects key=value, got {kv!r}")
            k, v = (s.strip() for s in kv.split("=", 1))
            if k not in BODY_KEYS:
                raise ValueError(f"--body key {k!r} is not one of {BODY_KEYS}")
            out[k] = v
    return out


def add_body_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--body", action="append", metavar="KEY=VALUE",
                   help=f"body option override (repeatable or comma-separated); keys: {', '.join(BODY_KEYS)}, e.g. "
                        "--body colliders=capsule,contact=v3")
    p.add_argument("--preset", choices=sorted(presets()),
                   help="body preset (hoigenbench.sim.body.BODY_PRESETS) applied before --body "
                        "(v3 = docs/CONTRACT.md section 10.5)")
    p.add_argument("--table", action="store_true", help="keep drink_water's table in front of the subject")
    p.add_argument("--subject", metavar="SET/VERSION/ID",
                   help="the subject, e.g. smplx/v1_1/neutral or clinicians/v2/c000 (default: drink_water's)")


def add_view_args(p: argparse.ArgumentParser) -> None:
    """Arguments of `hgb view` (hoigenbench/cli.py)."""
    p.add_argument("--scenario", default="fist", help=f"first scenario: {', '.join(SCENARIO_NAMES)} (default fist)")
    add_body_args(p)
    p.add_argument("--headless", action="store_true",
                   help="no window: step the scenario(s) for --seconds and print the HUD lines (a smoke test)")
    p.add_argument("--seconds", type=float, help="simulated seconds per scenario (headless; default: its duration)")
    p.add_argument("--all", action="store_true", help="headless: run every scenario in turn")
    p.add_argument("--speed", type=float, default=1.0, help="real-time factor of the live viewer (default 1.0)")
    p.add_argument("--loop", action="store_true", help="restart a scenario when it ends (default: go to the next)")
    # hgb view's defaults: the SMPL-X neutral subject on body preset v3 (falls back to clinicians/v2/c000, with a note,
    # when the SMPL-X files are missing); --preset / --subject / --body override them
    p.set_defaults(preset=VIEW_PRESET, subject=subject_label(VIEW_SUBJECT))
