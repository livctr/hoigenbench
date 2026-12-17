"""Offscreen MuJoCo rendering: scene stills, keyframe strips and videos.

    from hoigenbench.report.render import Renderer, render_scene_views, keyframe_strip, VideoWriter
    with Renderer(model, 640, 480) as r:
        img = r.render(data, "cam_front")            # (H, W, 3) uint8
    render_scene_views(scene, run_dir / "scene")     # scene/<camera>.png for every camera in constants["cameras"]

Rendering is headless through EGL (`MUJOCO_GL=egl`, set here if unset; it must be set before mujoco is first
imported, so entry points should import this module, or set the variable, early).

Looks: MJCF decides most of it (lights, skybox, floor material). `visual_xml()` returns fragments the scene
composer can splice in for a consistent look (gradient skybox, checker floor, key + fill lights, 4k shadow map).
When a model has no lights the renderer adds a key and a fill light to the scene itself, and when it has no skybox
the background is painted with a soft vertical gradient (via the depth buffer), so stills never come out on black.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path  # noqa: E402
from typing import Any, Iterable, Sequence  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

__all__ = ["Renderer", "render_scene_views", "keyframe_strip", "annotate", "save_png", "VideoWriter",
           "visual_xml", "camera_names", "VIRTUAL_CAMS", "hand_camera"]

# virtual cameras: not in the MJCF, recomputed from the current state at every render (Renderer.render(data, name))
VIRTUAL_CAMS = ("hand_left", "hand_right")
# view direction (from the look-at point to the camera) as weights of the hand's palm normal, its thumb side (index
# base minus little-finger base) and its finger direction (wrist to middle-finger base): a three-quarter view from the
# thumb side and the fingertips, which shows the thumb against the fingers and an object held between them; then
# raised to at least HAND_VIEW_MIN_UP (z of the unit direction) so a palm-down hand is not seen from below the table.
# The look-at point is the palm centre moved HAND_VIEW_OFFSET (m) along the palm normal and the finger direction,
# where a held object sits (picked by rendering a Fable run's bottle hold and cap turns, 2026-11-07)
HAND_VIEW = (0.35, 0.65, 0.65)
HAND_VIEW_MIN_UP = 0.1
HAND_VIEW_OFFSET = (0.035, 0.02)
HAND_VIEW_DISTANCE = 0.25

_FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
               "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]

# background gradient used when the model has no skybox (top, bottom), RGB 0-255
_BG_TOP = np.array([214, 221, 229], dtype=np.float32)
_BG_BOTTOM = np.array([158, 167, 178], dtype=np.float32)


def visual_xml(floor: bool = False, floor_size: float = 3.0) -> dict[str, str]:
    """MJCF fragments for a consistent look: {"visual": <visual> children, "asset": <asset> children,
    "worldbody": <worldbody> children}. Names are prefixed `hgb_`; the optional floor geom is named `floor`."""
    visual = (
        '<headlight ambient="0.32 0.32 0.32" diffuse="0.38 0.38 0.38" specular="0.05 0.05 0.05"/>\n'
        '<quality shadowsize="4096" offsamples="8"/>\n'
        '<global offwidth="1920" offheight="1080"/>\n'
        '<map znear="0.01" zfar="50" shadowclip="3" shadowscale="0.6" haze="0.15"/>\n'
    )
    asset = (
        '<texture name="hgb_sky" type="skybox" builtin="gradient" rgb1="0.86 0.89 0.92" rgb2="0.52 0.57 0.63"'
        ' width="512" height="3072"/>\n'
        '<texture name="hgb_floor" type="2d" builtin="checker" rgb1="0.80 0.80 0.79" rgb2="0.75 0.75 0.74"'
        ' width="512" height="512" mark="edge" markrgb="0.68 0.68 0.67"/>\n'
        '<material name="hgb_floor" texture="hgb_floor" texrepeat="6 6" texuniform="true" reflectance="0.04"/>\n'
    )
    world = (
        '<light name="hgb_key" pos="1.2 -1.6 3.2" dir="-0.35 0.45 -0.82" directional="true"'
        ' diffuse="0.55 0.55 0.55" specular="0.15 0.15 0.15" castshadow="true"/>\n'
        '<light name="hgb_fill" pos="-1.5 1.0 2.5" dir="0.45 -0.3 -0.84" directional="true"'
        ' diffuse="0.22 0.22 0.24" specular="0 0 0" castshadow="false"/>\n'
    )
    if floor:
        world += (f'<geom name="floor" type="plane" size="{floor_size} {floor_size} 0.05" material="hgb_floor"'
                  ' contype="1" conaffinity="1"/>\n')
    return {"visual": visual, "asset": asset, "worldbody": world}


def camera_names(model: mujoco.MjModel) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or f"camera{i}" for i in range(model.ncam)]


def _body(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def hand_frame(model: mujoco.MjModel, data: mujoco.MjData, side: str):
    """(palm centre, finger direction f, thumb-side direction l, palm normal n) of one hand ("left"/"right") from the
    current state, or None if the model has no such hand. n points out of the palm (toward the pads when the hand has
    them, else from the hand's chirality)."""
    pre = "Left" if side.lower().startswith("l") else "Right"
    ids = {k: _body(model, pre + "Hand" + k) for k in ("", "Middle2", "Index2", "Pinky2", "_pad_thenar",
                                                        "_pad_hypothenar")}
    if min(ids[""], ids["Middle2"], ids["Index2"], ids["Pinky2"]) < 0:
        return None
    x = data.xpos
    wrist, mid = x[ids[""]], x[ids["Middle2"]]
    c = 0.5 * (wrist + mid)
    f = mid - wrist
    f = f / (np.linalg.norm(f) + 1e-12)
    l = x[ids["Index2"]] - x[ids["Pinky2"]]
    l = l - f * (l @ f)
    l = l / (np.linalg.norm(l) + 1e-12)
    n = np.cross(l, f) if pre == "Right" else np.cross(f, l)
    if ids["_pad_thenar"] >= 0 and ids["_pad_hypothenar"] >= 0:
        pads = 0.5 * (x[ids["_pad_thenar"]] + x[ids["_pad_hypothenar"]]) - c
        if pads @ n < 0:
            n = -n
    return c, f, l, n


def hand_camera(model: mujoco.MjModel, data: mujoco.MjData, side: str, distance: float = HAND_VIEW_DISTANCE,
                weights=HAND_VIEW, min_up: float = HAND_VIEW_MIN_UP, offset=HAND_VIEW_OFFSET) -> mujoco.MjvCamera:
    """A free camera on one hand ("left"/"right"): a three-quarter view from its thumb side and fingertips (see
    HAND_VIEW), looking at the palm centre moved `offset` out of the palm, at `distance` m."""
    fr = hand_frame(model, data, side)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if fr is None:
        raise KeyError(f"no {side} hand in the model (bodies LeftHand/RightHand, *Middle2, *Index2, *Pinky2)")
    c, f, l, n = fr
    c = c + offset[0] * n + offset[1] * f
    v = weights[0] * n + weights[1] * l + weights[2] * f
    v = v / (np.linalg.norm(v) + 1e-12)
    if v[2] < min_up:
        h = v[:2]
        hn = np.linalg.norm(h)
        h = h / hn if hn > 1e-9 else np.array([0.0, -1.0])
        v = np.array([*(h * np.sqrt(1.0 - min_up ** 2)), min_up])
    fwd = -v                                               # MuJoCo free camera: position = lookat - distance * fwd
    cam.lookat[:] = c
    cam.distance = float(distance)
    cam.azimuth = float(np.degrees(np.arctan2(fwd[1], fwd[0])))
    cam.elevation = float(np.degrees(np.arcsin(np.clip(fwd[2], -1.0, 1.0))))
    return cam


def _font(size: int):
    for p in _FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


class Renderer:
    """Offscreen renderer for one model. `render(data, camera)` -> (H, W, 3) uint8.

    camera: a camera name from the MJCF, a virtual camera ("hand_left", "hand_right": close-ups that follow a hand,
    see hand_camera), an integer camera id, a `mujoco.MjvCamera`, or None / "free" for a free camera that frames the
    whole model. The model's offscreen buffer is enlarged in place if it is smaller than the
    requested size.
    """

    def __init__(self, model: mujoco.MjModel, width: int = 640, height: int = 480, *, shadows: bool = True,
                 reflections: bool = False, background: bool | None = None):
        self.model = model
        self.width, self.height = int(width), int(height)
        g = model.vis.global_
        if g.offwidth < self.width:
            g.offwidth = self.width
        if g.offheight < self.height:
            g.offheight = self.height
        self._r = mujoco.Renderer(model, self.height, self.width)
        self.opt = mujoco.MjvOption()
        flags = self._r.scene.flags
        flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
        flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = reflections
        flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = True
        has_sky = bool(np.any(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX)) if model.ntex else False
        self._paint_bg = (not has_sky) if background is None else bool(background)
        self._add_lights = model.nlight == 0
        self._free = None
        self._bg = None

    # ---- cameras --------------------------------------------------------------------------------------------
    def camera_id(self, name: str) -> int:
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cid < 0:
            raise KeyError(f"no camera {name!r} in the model; cameras: {camera_names(self.model)}")
        return cid

    def free_camera(self, azimuth: float = 90.0, elevation: float = -20.0, distance: float | None = None,
                    lookat: Sequence[float] | None = None) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self.model.stat.center if lookat is None else lookat
        cam.distance = 1.6 * self.model.stat.extent if distance is None else distance
        cam.azimuth, cam.elevation = azimuth, elevation
        return cam

    def _camera(self, camera: Any, data: mujoco.MjData | None = None):
        if camera is None or (isinstance(camera, str) and camera == "free"):
            if self._free is None:
                self._free = self.free_camera()
            return self._free
        if isinstance(camera, str) and camera in VIRTUAL_CAMS and data is not None:
            return hand_camera(self.model, data, camera.split("_", 1)[1])
        if isinstance(camera, str):
            return self.camera_id(camera)
        return camera

    # ---- rendering ------------------------------------------------------------------------------------------
    def _lights(self) -> None:
        scn = self._r.scene
        specs = [((1.2, -1.6, 3.2), (-0.35, 0.45, -0.82), 0.55, True),
                 ((-1.5, 1.0, 2.5), (0.45, -0.3, -0.84), 0.22, False)]
        for pos, d, diffuse, shadow in specs:
            if scn.nlight >= min(len(scn.lights), getattr(mujoco, "mjMAXLIGHT", 100)):
                return
            L = scn.lights[scn.nlight]
            L.pos[:] = pos
            L.dir[:] = np.asarray(d) / np.linalg.norm(d)
            L.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
            L.headlight = 0
            L.castshadow = int(shadow)
            L.diffuse[:] = diffuse
            L.ambient[:] = 0.0
            L.specular[:] = 0.12 if shadow else 0.0
            L.attenuation[:] = (1.0, 0.0, 0.0)
            L.cutoff, L.exponent = 180.0, 0.0
            if hasattr(L, "intensity"):
                L.intensity = 0.0
            if hasattr(L, "bulbradius"):
                L.bulbradius = 0.02
            scn.nlight += 1

    def _background(self) -> np.ndarray:
        if self._bg is None:
            t = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None, None]
            col = (1 - t) * _BG_TOP + t * _BG_BOTTOM
            self._bg = np.broadcast_to(col, (self.height, self.width, 3)).astype(np.uint8)
        return self._bg

    def render(self, data: mujoco.MjData, camera: Any = None) -> np.ndarray:
        """Render `data` (kinematics must be current, e.g. after mj_forward/mj_step) from `camera`."""
        self._r.update_scene(data, camera=self._camera(camera, data), scene_option=self.opt)
        if self._add_lights:
            self._lights()
        rgb = self._r.render().copy()
        if self._paint_bg:
            self._r.enable_depth_rendering()
            depth = self._r.render()
            self._r.disable_depth_rendering()
            far = self.model.vis.map.zfar * self.model.stat.extent
            mask = depth >= 0.999 * far
            if mask.any():
                rgb[mask] = self._background()[mask]
        return rgb

    def close(self) -> None:
        if getattr(self, "_r", None) is not None:
            self._r.close()
            self._r = None

    def __enter__(self) -> "Renderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---- images -------------------------------------------------------------------------------------------------
def save_png(img: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(path, optimize=True)
    return path


def annotate(img: np.ndarray, text: str, corner: str = "tl", size: int = 15) -> np.ndarray:
    """Draw `text` on a translucent dark label in a corner ("tl", "tr", "bl", "br"). Returns a new array."""
    im = Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    font = _font(size)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
    w, h = x1 - x0 + 12, y1 - y0 + 8
    W, H = im.size
    x = 6 if corner[1] == "l" else W - w - 6
    y = 6 if corner[0] == "t" else H - h - 6
    d.rounded_rectangle((x, y, x + w, y + h), radius=4, fill=(20, 22, 26, 170))
    d.text((x + 6 - x0, y + 4 - y0), text, fill=(245, 245, 245, 255), font=font)
    return np.asarray(Image.alpha_composite(im, over).convert("RGB"))


def keyframe_strip(images: Sequence[np.ndarray], labels: Sequence[str] | None = None, ncols: int | None = None,
                   pad: int = 4, bg: tuple[int, int, int] = (255, 255, 255), max_width: int | None = 2400) -> np.ndarray:
    """Tile frames into a grid (one row by default), each optionally labelled (e.g. "t = 12.3 s").
    Frames may differ in size; they are scaled to the first frame's size. The result is downscaled to max_width."""
    if not len(images):
        raise ValueError("no images")
    h, w = np.asarray(images[0]).shape[:2]
    n = len(images)
    ncols = n if ncols is None else max(1, min(ncols, n))
    nrows = (n + ncols - 1) // ncols
    canvas = Image.new("RGB", (ncols * w + (ncols + 1) * pad, nrows * h + (nrows + 1) * pad), bg)
    for i, img in enumerate(images):
        arr = np.asarray(img, dtype=np.uint8)
        if labels is not None and i < len(labels) and labels[i]:
            arr = annotate(arr, str(labels[i]))
        im = Image.fromarray(arr)
        if im.size != (w, h):
            im = im.resize((w, h), Image.LANCZOS)
        r, c = divmod(i, ncols)
        canvas.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    if max_width and canvas.width > max_width:
        canvas = canvas.resize((max_width, round(canvas.height * max_width / canvas.width)), Image.LANCZOS)
    return np.asarray(canvas)


class VideoWriter:
    """H.264 mp4 (yuv420p, faststart) that browsers play. `append(frame)`; `close()` (or use as a context)."""

    def __init__(self, path: str | Path, fps: float = 30.0, quality: int = 6):
        import imageio.v2 as imageio
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._w = imageio.get_writer(str(self.path), fps=fps, codec="libx264", quality=quality,
                                     macro_block_size=16, pixelformat="yuv420p",
                                     ffmpeg_params=["-movflags", "+faststart"])
        self.n = 0

    def append(self, frame: np.ndarray) -> None:
        self._w.append_data(np.asarray(frame, dtype=np.uint8))
        self.n += 1

    def close(self) -> None:
        if self._w is not None:
            self._w.close()
            self._w = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---- scenes -------------------------------------------------------------------------------------------------
def _initial_data(scene) -> mujoco.MjData:
    """Best-effort initial state of a Scene: a scene-provided factory, else keyframe 0, else qpos0."""
    for attr in ("initial_data", "make_data", "reset_data"):
        fn = getattr(scene, attr, None)
        if callable(fn):
            d = fn()
            if isinstance(d, mujoco.MjData):
                mujoco.mj_forward(scene.model, d)
                return d
    d = getattr(scene, "data", None)
    if isinstance(d, mujoco.MjData):
        return d
    fn = getattr(scene, "initial_state", None)          # hoigenbench.sim.scene.Scene: settled (qpos, qvel, ctrl)
    if callable(fn):
        qpos, qvel, ctrl = fn()
        d = mujoco.MjData(scene.model)
        d.qpos[:], d.qvel[:], d.ctrl[:] = qpos, qvel, ctrl
        mujoco.mj_forward(scene.model, d)
        return d
    model = scene.model
    d = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, d, 0)
    mujoco.mj_forward(model, d)
    return d


def render_scene_views(scene, out_dir: str | Path, width: int = 640, height: int = 480,
                       data: mujoco.MjData | None = None, cameras: Iterable[str] | None = None) -> list[Path]:
    """PNG of the scene's initial state from every camera: <out_dir>/<camera>.png. Returns the paths.

    scene: anything with `.model` (MjModel) and optionally `.constants["cameras"]`; pass `data` to render a
    specific state (e.g. the settled state after `Env.reset()`), otherwise the scene's own initial data is used
    (`scene.initial_data()` if it exists, else keyframe 0, else qpos0)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = scene.model
    if data is None:
        data = _initial_data(scene)
    consts = getattr(scene, "constants", None) or {}
    cams = list(cameras) if cameras is not None else list(consts.get("cameras") or camera_names(model))
    paths = []
    with Renderer(model, width, height) as r:
        if not cams:
            cams = ["free"]
        for cam in cams:
            paths.append(save_png(r.render(data, cam), out_dir / f"{cam}.png"))
    return paths
