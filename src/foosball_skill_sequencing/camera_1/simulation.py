"""
Mock-Kamera (für Tests/Offline dev)
    > erzeugt Bildarray ``ìmg`` (uint8)
    > setzt hellen Punkt, der sich pro Frame bewegt (deterministisches Muster)
    > optional: schwaches Rauschen addieren
    > weiche FPS-Rate (sleep bis Zielzeit)
"""

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .types import Frame


@dataclass
class MockCameraDevice:
    """
    Deterministic synthetic camera device to develop without hardware.

    Produces a moving dot pattern so downstream CV can be tested.
    """
    width: int = 640
    height: int = 480
    fps: float = 30.0
    pixel_format: str = "Mono8"
    add_noise: bool = True
    seed: int = 0

    _is_open: bool = False
    _frame_id: int = 0
    _t0: float = 0.0
    _rng: Optional[np.random.Generator] = None

    def open(self) -> None:
        self._is_open = True
        self._frame_id = 0
        self._t0 = time.perf_counter()
        self._rng = np.random.default_rng(self.seed)

    def close(self) -> None:
        self._is_open = False

    def is_open(self) -> bool:
        return self._is_open

    def grab(self) -> Frame:
        if not self._is_open:
            raise RuntimeError("MockCameraDevice is not open()")

        # Frame pacing (soft real-time)
        period = 1.0 / max(self.fps, 1e-6)
        target_t = self._t0 + self._frame_id * period
        while True:
            now = time.perf_counter()
            if now >= target_t:
                break
            time.sleep(min(0.001, target_t - now))

        ts_host = time.perf_counter()

        # Synthetic image: moving bright dot + optional noise
        img = np.zeros((self.height, self.width), dtype=np.uint8)
        cx = int((self._frame_id * 5) % self.width)
        cy = int((self._frame_id * 3) % self.height)
        img[cy, cx] = 255

        if self.add_noise and self._rng is not None:
            noise = self._rng.integers(0, 8, size=img.shape, dtype=np.uint8)
            img = np.clip(img + noise, 0, 255).astype(np.uint8)

        meta = {
            "device": "mock",
            "pixel_format": self.pixel_format,
            "fps": self.fps,
            "roi": {"width": self.width, "height": self.height, "offset_x": 0, "offset_y": 0},
        }

        frame = Frame(
            image=img,
            ts_host_s=ts_host,
            ts_device_ns=None,
            frame_id=self._frame_id,
            camera_meta=meta,
        )
        self._frame_id += 1
        return frame
