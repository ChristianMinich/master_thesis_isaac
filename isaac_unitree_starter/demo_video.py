"""Demo videos of a rollout: prompt, scene view, the Go2's own camera, floor plan and metrics.

`Composer` draws a frame from plain values and needs no simulator. `DemoRecorder` adds the
scene camera, reads the robot, and writes the MP4 (needs `imageio-ffmpeg`).

The scene view, floor plan and all numbers except the plan come from the simulator; none of
them is shown to the world model. The orange line is where the model expects to walk next.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1920, 1080)
SCENE_BOX = (24, 112, 1232, 692)  # x, y, w, h
ROBOT_BOX = (1272, 112, 624, 468)
METRICS_BOX = (24, 820, 1232, 236)
MAP_BOX = (1272, 596, 624, 460)

PAGE, SURFACE, INK, MUTED, GRID = "#0b0b0b", "#191919", "#efefef", "#9c9c9c", "#303030"
BLUE, ORANGE = "#338ced", "#e76624"
STATUS = {"walking": (BLUE, "WALKING"), "waiting": ("#474747", "READY"), "goal": ("#0aac23", "GOAL REACHED")}
FAILED = "#dc3c3d"
FONT_DIR = Path("C:/Windows/Fonts")


def _font(size: int, bold: bool = False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        for candidate in (FONT_DIR / name, name):
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default(size)


@dataclass
class FloorPlan:
    """Surface heights at origin + (i, j) * cell."""

    heights: np.ndarray
    origin: tuple[float, float]
    cell: float

    @classmethod
    def from_scanner(cls, scanner, center, half_extent, cell: float = 0.025) -> FloorPlan:
        xs, ys = (np.arange(c - h, c + h + cell / 2, cell) for c, h in zip(center, half_extent))
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        heights = scanner.heights_at(np.column_stack([gx.ravel(), gy.ravel()]), 1.5).cpu().numpy()
        return cls(heights.reshape(gx.shape), (float(xs[0]), float(ys[0])), cell)

    def image(self) -> np.ndarray:
        """North-up RGB: dark floor, lighter with height, black where there is nothing."""
        shade = np.interp(self.heights, (-0.05, 0.0, 0.03, 0.3, 1.5), (52, 52, 78, 120, 175))
        shade[self.heights < -0.3] = 12
        return np.repeat(shade.astype(np.uint8).T[::-1, :, None], 3, axis=2)

    def sees(self, eye, xy, target_z: float = 0.3) -> bool:
        """Whether nothing on the floor plan blocks the view from `eye` to a robot at `xy`."""
        t = np.linspace(0.05, 0.95, 60)
        points = np.asarray(eye[:2]) + t[:, None] * (np.asarray(xy) - np.asarray(eye[:2]))
        i, j = np.rint((points - self.origin) / self.cell).astype(int).T
        inside = (i >= 0) & (i < self.heights.shape[0]) & (j >= 0) & (j < self.heights.shape[1])
        ray = eye[2] + t * (target_z - eye[2])
        return bool((self.heights[i[inside], j[inside]] < ray[inside]).all())


@dataclass
class State:
    """Everything one frame shows besides the camera images."""

    prompt: str = ""
    detail: str = ""
    status: str = "waiting"  # waiting, walking, goal, or a failure to spell out
    time_s: float = 0.0
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    goal: tuple[float, float] | None = None
    speed: float = 0.0
    turn_rate: float = 0.0
    command: tuple[float, float, float] = (0.0, 0.0, 0.0)
    walked_m: float = 0.0
    clearance_m: float | None = None
    plan_error_m: float | None = None
    track: list[tuple[float, float]] = field(default_factory=list)
    route: list[tuple[float, float]] = field(default_factory=list)  # way around furniture, from the floor map
    plan: np.ndarray | None = None  # (H, 2) world positions
    distances: list[tuple[float, float]] = field(default_factory=list)  # (time, metres to goal)


class Composer:
    def __init__(self, plan: FloorPlan, title: str, goal_radius: float) -> None:
        self.plan, self.title, self.goal_radius = plan, title, goal_radius
        self.fonts = {(s, b): _font(s, b) for s in (18, 20, 22, 34, 38) for b in (False, True)}
        x, y, w, h = MAP_BOX
        image = plan.image()
        self.scale = min((w - 24) / image.shape[1], (h - 60) / image.shape[0])  # screen px per plan cell
        size = (round(image.shape[1] * self.scale), round(image.shape[0] * self.scale))
        self.map_at = (x + (w - size[0]) // 2, y + 44 + (h - 56 - size[1]) // 2)
        self.map_size = size
        self.base = Image.new("RGB", SIZE, PAGE)
        draw = ImageDraw.Draw(self.base)
        for bx, by, bw, bh in (MAP_BOX, METRICS_BOX):
            draw.rounded_rectangle((bx, by, bx + bw, by + bh), 10, fill=SURFACE)
        x, y = self.map_at
        draw.rectangle((x - 3, y - 3, x + size[0] + 2, y + size[1] + 2), outline="#474747", width=3)
        self.base.paste(Image.fromarray(image).resize(size, Image.LANCZOS), self.map_at)

    def _screen(self, xy) -> tuple[float, float]:
        i, j = ((xy[k] - self.plan.origin[k]) / self.plan.cell * self.scale for k in (0, 1))
        return self.map_at[0] + i, self.map_at[1] + self.map_size[1] - j

    def _text(self, draw, xy, text, size=20, bold=False, fill=INK, anchor="la") -> None:
        draw.text(xy, text, font=self.fonts[size, bold], fill=fill, anchor=anchor)

    def compose(self, scene: np.ndarray, robot: np.ndarray, s: State) -> np.ndarray:
        frame = self.base.copy()
        for image, (x, y, w, h), label in ((scene, SCENE_BOX, "Scene view"), (robot, ROBOT_BOX, "Go2 camera")):
            frame.paste(Image.fromarray(cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)), (x, y))
            draw = ImageDraw.Draw(frame)
            width = draw.textlength(label, font=self.fonts[20, True])
            draw.rounded_rectangle((x + 12, y + 12, x + 32 + width, y + 46), 6, fill=PAGE)
            self._text(draw, (x + 22, y + 29), label, 20, True, anchor="lm")
        self._header(draw, s)
        self._metrics(draw, s)
        self._map(draw, s)
        return np.asarray(frame)

    def _header(self, draw, s: State) -> None:
        self._text(draw, (24, 12), self.title, 20, fill=MUTED)
        self._text(draw, (24, 42), s.prompt, 38, True)
        color, label = STATUS.get(s.status, (FAILED, s.status.upper()))
        icon = 0 if color not in (FAILED, "#0aac23") else 28
        left = 1896 - draw.textlength(label, font=self.fonts[22, True]) - 44 - icon
        draw.rounded_rectangle((left, 22, 1896, 66), 22, fill=color)
        self._text(draw, (left + 22 + icon, 44), label, 22, True, "#ffffff", "lm")
        if color == FAILED:
            draw.line((left + 20, 37, left + 34, 51), fill="#ffffff", width=4)
            draw.line((left + 34, 37, left + 20, 51), fill="#ffffff", width=4)
        elif icon:
            draw.line((left + 18, 45, left + 25, 52, left + 37, 37), fill="#ffffff", width=4, joint="curve")
        self._text(draw, (1896, 76), s.detail, 18, fill=MUTED, anchor="ra")

    def _metrics(self, draw, s: State) -> None:
        x, y, _, _ = METRICS_BOX

        def number(value, unit, digits=2):
            return "\u2013" if value is None else f"{value:.{digits}f} {unit}"

        distance = s.distances[-1][1] if s.distances else None
        tiles = (
            ("Distance to goal", number(distance, "m"), f"arrived within {self.goal_radius:.1f} m"),
            ("Forward speed", number(s.speed, "m/s"), f"commanded {s.command[0]:.2f}"),
            ("Turn rate", number(s.turn_rate, "rad/s"), f"commanded {s.command[2]:.2f}"),
            ("Walked", number(s.walked_m, "m"), f"in {s.time_s:.1f} s"),
            ("Nearest obstacle", number(s.clearance_m, "m"), "from robot centre"),
            ("Prediction error", number(s.plan_error_m, "m"), "plan vs walked, 1.5 s"),
        )
        tiles = [tile for tile in tiles if tile[0] != "Nearest obstacle" or s.clearance_m is not None]
        for k, (name, value, note) in enumerate(tiles):
            tx, ty = x + 20 + (k % 3) * 232, y + 14 + (k // 3) * 110
            self._text(draw, (tx, ty), name, 18, fill=MUTED)
            self._text(draw, (tx, ty + 24), value, 34, True)
            self._text(draw, (tx, ty + 68), note, 18, fill=MUTED)
        self._chart(draw, s, (x + 768, y + 44, 440, 150))

    def _chart(self, draw, s: State, box) -> None:
        x, y, w, h = box
        self._text(draw, (x - 32, y - 32), "Distance to goal (m)", 18, fill=MUTED)
        top = max(1.0, math.ceil(max((d for _, d in s.distances), default=1.0)))
        span = max(5.0, math.ceil((s.distances[-1][0] if s.distances else 0.0) / 5.0) * 5.0)

        def at(t, d):
            return x + w * t / span, y + h * (1 - d / top)

        for value in (0.0, top / 2, top):
            draw.line((*at(0, value), *at(span, value)), fill=GRID)
            self._text(draw, (x - 8, at(0, value)[1]), f"{value:g}", 18, fill=MUTED, anchor="rm")
        for value in (0.0, span / 2, span):
            self._text(draw, (at(value, 0)[0], y + h + 6), f"{value:g} s", 18, fill=MUTED, anchor="ma")
        ax, ay = at(0, self.goal_radius)
        for dash in range(0, w, 14):
            draw.line((ax + dash, ay, ax + dash + 7, ay), fill=MUTED)
        self._text(draw, (x + w, ay - 2), "arrived", 18, fill=MUTED, anchor="rd")
        if len(s.distances) > 1:
            points = [at(t, min(d, top)) for t, d in s.distances]
            draw.line(points, fill=BLUE, width=3, joint="curve")
            px, py = points[-1]
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=BLUE, outline=SURFACE, width=2)

    def _map(self, draw, s: State) -> None:
        x, y, w, _ = MAP_BOX
        self._text(draw, (x + 14, y + 10), "Floor plan", 20, True)
        lx = x + 150
        for color, label in ((BLUE, "walked"), (ORANGE, "model's plan"), (MUTED, "route"), ("#0aac23", "goal")):
            draw.line((lx, y + 25, lx + 22, y + 25), fill=color, width=4)
            self._text(draw, (lx + 30, y + 25), label, 18, fill=MUTED, anchor="lm")
            lx += 54 + draw.textlength(label, font=self.fonts[18, False])
        if s.goal is not None:
            gx, gy = self._screen(s.goal)
            r = self.goal_radius / self.plan.cell * self.scale
            draw.ellipse((gx - r, gy - r, gx + r, gy + r), outline="#0aac23", width=3)
            draw.ellipse((gx - 4, gy - 4, gx + 4, gy + 4), fill="#0aac23")
        if s.route:
            draw.line([self._screen(p) for p in (s.pose[:2], *s.route)], fill=MUTED, width=2, joint="curve")
        if len(s.track) > 1:
            draw.line([self._screen(p) for p in s.track], fill=BLUE, width=4, joint="curve")
        if s.plan is not None and len(s.plan):
            draw.line([self._screen(p) for p in (s.pose[:2], *s.plan)], fill=ORANGE, width=4, joint="curve")
        px, py, yaw = s.pose
        half = max(0.35, 9 * self.plan.cell / self.scale)
        body = [(px + half * a * math.cos(yaw + b), py + half * a * math.sin(yaw + b)) for a, b in ((1, 0), (0.8, 2.5), (0.8, -2.5))]
        draw.polygon([self._screen(p) for p in body], fill=INK, outline=PAGE)


class DemoRecorder:
    TICKS_PER_IMAGE = 2  # 50 Hz ticks -> 25 fps, real time
    HORIZON_FRAMES = 15  # the planner's 1.5 s at 10 Hz
    FOLLOW_OFFSET = (-2.3, -1.1, 1.5)

    def __init__(self, path: Path, title: str, scene, scanner, clearance, goal_radius: float) -> None:
        import imageio_ffmpeg
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

        self.plan = FloorPlan.from_scanner(scanner, scene.bounds_center, scene.bounds_half_extent)
        self.composer = Composer(self.plan, title, goal_radius)
        self.clearance, self.viewpoints = clearance, scene.camera_points
        self.camera = RtxCamera("/World/DemoCamera", tick_rate=50.0, translations=np.array([0.0, 0.0, 2.0]))
        self.camera.camera.set_apertures(horizontal_apertures=[20.955], vertical_apertures=[20.955 * SCENE_BOX[3] / SCENE_BOX[2]])
        self.camera.camera.set_focal_lengths(13.5)  # ~76 degrees wide
        self.camera.camera.set_clipping_ranges(0.05, 100.0)
        self.sensor = CameraSensor(self.camera, resolution=(SCENE_BOX[3], SCENE_BOX[2]), annotators=["rgb"])
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.writer = imageio_ffmpeg.write_frames(
            str(path), SIZE, fps=25, codec="libx264", macro_block_size=2, output_params=["-crf", "20", "-movflags", "+faststart"]
        )
        self.writer.send(None)
        self.state, self.ticks, self.images = State(), 0, 0
        self.eye = self.look = None
        self.recent: deque = deque(maxlen=11)

    def begin(self, prompt: str, detail: str, goal, pose) -> None:
        """Start a new prompt; the robot has not moved yet."""
        self.state = State(prompt=prompt, detail=detail, goal=None if goal is None else tuple(goal[:2]), pose=pose)
        self.recent.clear()
        self.pending: deque = deque()
        self.errors: list[float] = []
        self.fixed = self._viewpoint(pose, self.state.goal or pose[:2])

    def _viewpoint(self, pose, goal):
        """The fixed camera that sees most of the straight way to the goal, or None to follow the robot."""
        if not self.viewpoints:
            return None
        way = [np.asarray(pose[:2]) + t * (np.asarray(goal) - pose[:2]) for t in np.linspace(0, 1, 9)]

        def score(eye):
            nearest = min(math.dist(eye[:2], p) for p in way)
            return sum(self.plan.sees(eye, p) for p in way) - 9 * (nearest < 1.3), -math.dist(eye[:2], way[4])

        return max(self.viewpoints, key=score)

    def decision(self, pose, plan_body: np.ndarray | None) -> None:
        """Called at each 10 Hz decision with the model's planned path in the body frame."""
        s = self.state
        x, y, yaw = pose
        if plan_body is None:
            s.plan = None
            return
        c, sn = math.cos(yaw), math.sin(yaw)
        s.plan = plan_body @ np.array([[c, sn], [-sn, c]]) + (x, y)
        self.pending.append(s.plan[-1])
        if len(self.pending) > self.HORIZON_FRAMES:
            self.errors.append(math.dist(self.pending.popleft(), (x, y)))
            s.plan_error_m = float(np.mean(self.errors))

    def tick(self, go2, pose, command, walking: bool, dt: float) -> None:
        """Call once per 50 Hz simulation update."""
        s, self.ticks = self.state, self.ticks + 1
        s.pose, s.command = pose, tuple(float(v) for v in command)
        self.recent.append(pose)
        if len(self.recent) > 1:
            (x0, y0, a), (x1, y1, b) = self.recent[0], self.recent[-1]
            span = (len(self.recent) - 1) * dt
            s.speed = ((x1 - x0) * math.cos(b) + (y1 - y0) * math.sin(b)) / span
            s.turn_rate = ((b - a + math.pi) % (2 * math.pi) - math.pi) / span
        if walking:
            s.status, s.time_s = "walking", s.time_s + dt
            if self.ticks % 5 == 0:
                if s.track:
                    s.walked_m += math.dist(s.track[-1], pose[:2])
                s.track.append(pose[:2])
                if s.goal is not None:
                    s.distances.append((s.time_s, math.dist(s.goal, pose[:2])))
        if self.clearance is not None:
            s.clearance_m = self.clearance.at(pose[:2])
        self._aim(pose)
        if self.ticks % self.TICKS_PER_IMAGE:
            return
        scene, _ = self.sensor.get_data("rgb")
        robot = go2.sensors.read_camera()["rgb"]
        if scene is None or robot is None:
            return
        frame = self.composer.compose(scene.numpy()[..., :3].copy(), robot[..., :3].copy(), s)
        self.writer.send(np.ascontiguousarray(frame).tobytes())
        self.images += 1

    def finish(self, outcome: str) -> None:
        self.state.status, self.state.plan, self.state.route = outcome, None, []

    def _aim(self, pose) -> None:
        import omni.usd
        from pxr import Gf

        x, y, yaw = pose
        look = np.array([x, y, 0.25])
        eye = np.array(self.fixed if self.fixed is not None else np.add((x, y, 0.0), self.FOLLOW_OFFSET))
        blend = 1.0 if self.eye is None or self.ticks < 5 else 0.06
        cut = self.eye is not None and self.fixed is not None and np.linalg.norm(eye - self.eye) > 0.5
        self.eye = eye if self.eye is None or cut else self.eye + blend * (eye - self.eye)
        self.look = look if self.look is None or cut else self.look + blend * (look - self.look)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*self.eye.tolist()), Gf.Vec3d(*self.look.tolist()), Gf.Vec3d(0, 0, 1))
        rotation = view.GetInverse().ExtractRotationQuat()
        prim = omni.usd.get_context().get_stage().GetPrimAtPath("/World/DemoCamera")
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*self.eye.tolist()))
        orient = prim.GetAttribute("xformOp:orient")
        kind = Gf.Quatf if "quatf" in str(orient.GetTypeName()) else Gf.Quatd
        orient.Set(kind(rotation.GetReal(), *rotation.GetImaginary()))

    def close(self) -> None:
        self.writer.close()
        print(f">>> [demo] {self.images} frames ({self.images / 25:.0f} s) written to {self.path}", flush=True)
