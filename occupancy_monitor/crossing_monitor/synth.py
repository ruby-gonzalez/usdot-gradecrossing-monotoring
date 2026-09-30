"""Synthetic crossing scenes with exact ground truth.

Used by the tests and the absorption demo. The scene is a textured road
crossing a pair of rails, with configurable objects, lighting changes, cast
shadows, camera jitter and sensor noise. It is *not* photo-realistic; it
exists to check each behaviour in isolation (e.g. "does a car stopped for 10
minutes stay detected?") where real footage with ground truth is not
available yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterator

import cv2
import numpy as np

W, H = 640, 360
ZONE = np.array([[0, 150], [W, 150], [W, 220], [0, 220]], np.float32)   # rails band (before margin)


def _background(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.float32)
    # Sky + buildings (static, textured features for alignment).
    img[:90] = np.linspace(210, 170, 90)[:, None, None] * np.array([1.0, 0.95, 0.85])
    for _ in range(14):
        x, w = rng.integers(0, W - 60), rng.integers(30, 90)
        top = rng.integers(20, 70)
        img[top:90, x:x + w] = rng.uniform(60, 160, 3)
        for wy in range(top + 6, 86, 12):
            for wx in range(x + 5, x + w - 8, 14):
                img[wy:wy + 5, wx:wx + 7] = rng.uniform(20, 240)
    # Grass verge.
    img[90:140] = np.array([70, 120, 80]) + rng.normal(0, 14, (50, W, 1))
    # Asphalt road + gravel ballast across the crossing.
    img[140:H] = 105 + rng.normal(0, 7, (H - 140, W, 1))
    img[150:220] = 125 + rng.normal(0, 16, (70, W, 1))
    for x in range(0, W - 9, 22):                              # ties
        img[160:210, x:x + 9] = 70 + rng.normal(0, 6, (50, 9, 1))
    for y in (170, 196):                                       # rails
        img[y:y + 4] = 190
        img[y + 4:y + 6] = 40
    # Road markings and a curb (features below the zone).
    img[300:304, :] = 230
    for x in range(20, W, 80):
        img[260:266, x:x + 40] = 225
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.clip(img, 0, 255)


def _car(seed: int, size=(46, 84)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w, h = size
    car = np.zeros((h, w, 3), np.float32)
    car[:] = rng.uniform(30, 220, 3)
    car[8:24, 5:w - 5] = (40, 50, 60)          # windshield
    car[h - 22:h - 10, 5:w - 5] = (40, 50, 60)  # rear window
    car[:, :3] = car[:, -3:] = 25               # outline / shading
    car[30:34, :] = car[30:34, :] * 0.6
    return car


def _debris(seed: int, size=(30, 24)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w, h = size
    base = rng.uniform(60, 200, 3)
    return np.clip(base + rng.normal(0, 30, (h, w, 1)), 0, 255).astype(np.float32)


@dataclass
class Actor:
    sprite: np.ndarray
    path: Callable[[float], tuple[float, float] | None]   # t -> top-left (x, y) or None


def linear_stop(x: float, y0: float, y_stop: float, y1: float, t_in: float, t_stop: float,
                t_go: float, speed: float = 120.0) -> Callable[[float], tuple[float, float] | None]:
    """Enter at y0 at t_in, drive to y_stop, stop at t_stop..t_go, then leave toward y1."""
    arrive = t_in + abs(y_stop - y0) / speed
    t_stop = max(t_stop, arrive)

    def path(t):
        if t < t_in:
            return None
        if t < arrive:
            return x, y0 + (y_stop - y0) * (t - t_in) / max(arrive - t_in, 1e-6)
        if t < t_go:
            return x, y_stop
        y = y_stop + speed * (t - t_go) * np.sign(y1 - y_stop)
        if (y - y1) * np.sign(y1 - y_stop) > 0:
            return None
        return x, y
    return path


@dataclass
class Scene:
    name: str
    duration: float
    fps: float
    actors: list[Actor] = field(default_factory=list)
    gain: Callable[[float], float] = lambda t: 1.0
    shadow: Callable[[float], np.ndarray | None] = lambda t: None   # multiplicative HxW map
    jitter: Callable[[float], tuple[float, float, float]] = lambda t: (0.0, 0.0, 0.0)
    noise: float = 2.0
    events: list[dict] = field(default_factory=list)   # ground truth
    seed: int = 0

    def __post_init__(self):
        self._bg = _background(self.seed)
        self._rng = np.random.default_rng(self.seed + 1)

    @property
    def zone(self) -> np.ndarray:
        return ZONE.copy()

    def empty_reference(self) -> np.ndarray:
        return self._bg.astype(np.uint8)

    def render(self, t: float) -> np.ndarray:
        img = self._bg * self.gain(t)
        for actor in self.actors:
            pos = actor.path(t)
            if pos is None:
                continue
            x, y = int(round(pos[0])), int(round(pos[1]))
            sh, sw = actor.sprite.shape[:2]
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + sw), min(H, y + sh)
            if x1 > x0 and y1 > y0:
                img[y0:y1, x0:x1] = actor.sprite[y0 - y:y1 - y, x0 - x:x1 - x] * self.gain(t)
        s = self.shadow(t)
        if s is not None:
            img = img * s[..., None]
        dx, dy, ang = self.jitter(t)
        if dx or dy or ang:
            m = cv2.getRotationMatrix2D((W / 2, H / 2), np.degrees(ang), 1.0)
            m[:, 2] += (dx, dy)
            img = cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REFLECT)
        img = img + self._rng.normal(0, self.noise, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        n = int(round(self.duration * self.fps))
        for i in range(n):
            t = i / self.fps
            yield t, self.render(t)


def _soft_band(y0: int, y1: int, x0: int, x1: int, factor: float, blur: int = 21) -> np.ndarray:
    m = np.ones((H, W), np.float32)
    m[y0:y1, x0:x1] = factor
    return cv2.GaussianBlur(m, (blur, blur), 0)


def scenario(name: str, fps: float = 10.0) -> Scene:
    """Named test scenarios. Ground-truth events mark what *should* alarm."""
    car = _car(3)
    if name == "empty":
        return Scene(name, 20.0, fps)
    if name == "pass_through":
        # Crosses the rails without stopping (~1.5 s in the zone).
        path = linear_stop(300, 0, 0, H, 2.0, 2.0, 2.0, speed=110.0)
        return Scene(name, 12.0, fps, [Actor(car, path)])
    if name == "traffic_stream":
        # Slow, bumper-to-bumper traffic crossing for 25 s: every cell of the
        # lane is covered almost continuously, but nothing ever stops.
        actors = []
        for k in range(12):
            t_in = 1.0 + k * 1.9                 # 84 px car + ~30 px gap at 60 px/s
            actors.append(Actor(_car(10 + k), linear_stop(300, -84, -84, H, t_in, t_in, t_in, speed=60.0)))
        return Scene(name, 30.0, fps, actors)
    if name == "stopped_car":
        path = linear_stop(300, 20, 145, H, 2.0, 0, 25.0)
        return Scene(name, 35.0, fps, [Actor(car, path)],
                     events=[{"start": 3.0, "end": 25.0, "label": "vehicle", "should_alarm": True}])
    if name == "long_stop":
        path = linear_stop(300, 20, 145, H, 2.0, 0, 605.0)
        return Scene(name, 615.0, fps, [Actor(car, path)],
                     events=[{"start": 3.0, "end": 605.0, "label": "vehicle", "should_alarm": True}])
    if name == "debris":
        rock = _debris(7)
        return Scene(name, 25.0, fps, [Actor(rock, lambda t: (410, 175) if t >= 5.0 else None)],
                     events=[{"start": 5.0, "end": 25.0, "label": "unknown", "should_alarm": True}])
    if name == "lighting":
        def gain(t):
            if t < 5:
                return 1.0
            if t < 10:
                return 1.0 - 0.45 * (t - 5) / 5      # sunset-like ramp to 0.55
            if t < 15:
                return 0.55
            return 1.2                                # sudden sun
        return Scene(name, 25.0, fps, gain=gain)
    if name == "shadow":
        pole = _soft_band(0, H, 200, 214, 0.55)       # stationary pole shadow across the zone
        def shadow(t):
            if t < 4:
                return None
            cloud_x = int((t - 4) * 60) - 300          # cloud edge sweeping across
            cloud = _soft_band(0, H, max(0, cloud_x), max(0, cloud_x + 250), 0.7, blur=61)
            return pole * cloud
        return Scene(name, 25.0, fps, shadow=shadow)
    if name == "jitter_stop":
        rng = np.random.default_rng(5)
        table = rng.normal(0, 1, (int(40 * fps) + 1, 3)) * np.array([2.5, 2.5, 0.004])
        path = linear_stop(300, 20, 145, H, 2.0, 0, 25.0)
        return Scene(name, 35.0, fps, [Actor(car, path)],
                     jitter=lambda t: tuple(table[min(int(t * fps), len(table) - 1)]),
                     events=[{"start": 3.0, "end": 25.0, "label": "vehicle", "should_alarm": True}])
    raise ValueError(f"unknown scenario {name}")


SCENARIOS = ["empty", "pass_through", "traffic_stream", "stopped_car", "long_stop", "debris", "lighting", "shadow", "jitter_stop"]
