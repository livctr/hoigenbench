"""hoigenbench: a 100-scenario benchmark for human-object-interaction motion generation."""
import os as _os

_os.environ.setdefault("MUJOCO_GL", "egl")   # offscreen rendering on a headless machine; must precede `import mujoco`
