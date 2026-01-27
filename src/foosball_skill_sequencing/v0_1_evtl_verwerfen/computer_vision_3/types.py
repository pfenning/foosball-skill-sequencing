# src/foosball_skill_sequencing/computer_vision_3/types.py
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, List

import numpy as np


class FrameStatus(str, Enum):
    OK = "ok"
    DROPPED = "dropped"
    ERROR = "error"


@dataclass(frozen=True)
class CVFrameInput:
    frame: np.ndarray
    timestamp_s: Optional[float] = None
    frame_index: Optional[int] = None
    meta: Dict[str, Any] = None


@dataclass(frozen=True)
class RodObservation:
    rod_name: str
    x_line: int
    y_trans_px: Optional[float]
    angle_deg: Optional[float]
    corr_peak: Optional[float]
    status: str
    debug: Dict[str, Any]


@dataclass(frozen=True)
class CVFrameResult:
    status: FrameStatus
    preprocess_meta: Dict[str, Any]
    rods: List[RodObservation]
    ball: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
