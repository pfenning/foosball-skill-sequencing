# src/foosball_skill_sequencing/acquisition/basler_camera/basler_config.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional

PixelFormat = Literal["Mono8", "BayerRG8", "RGB8"]

@dataclass(frozen=True)
class BaslerConfig:
    # camera selection
    serial_number: Optional[str] = None  # if None: first device

    # acquisition
    fps: float = 250.0
    exposure_time_us: float = 3500.0
    pixel_format: PixelFormat = "Mono8"

    # ROI
    width: int = 1432
    height: int = 900
    offset_x: int = 24
    offset_y: int = 96

    # pylon retrieve
    retrieve_timeout_ms: int = 5000

    # internal buffers (pylon)
    # NOTE: optional tuning, depends on driver/camera
    max_num_buffer: Optional[int] = None  # e.g. 50..500
