# src/foosball_skill_sequencing/acquisition/camera_config.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class AcquisitionConfig:
    fps: float = 250.0
    duration_s: float = 10.0  # hard constraint
    # save_png: bool = True     # raw frames as PNG
    # png_compression: int = 3  # 0..9 (tradeoff speed vs size)
    stop_on_enter: bool = True

    # bookkeeping
    run_id: Optional[str] = None  # if None: generated
