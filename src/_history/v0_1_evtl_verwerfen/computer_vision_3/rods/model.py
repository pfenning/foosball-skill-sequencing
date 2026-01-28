"""
Rod-Observation Schema + validity checks
"""
# src/foosball_skill_sequencing/computer_vision_3/rods/model.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass(frozen=True)
class RodState:
    rod_name: str
    x_line: int
    y_trans_px: Optional[float]
    angle_deg: Optional[float]
    corr_peak: Optional[float]
    status: str
    debug: Dict[str, Any]
