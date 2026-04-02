from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class BallPositionCalibrationProduct:
    ball_pos_calib_id: str
    artifacts_dir: Path

    rod_calib_id: Optional[str]
    camera_calib_id: Optional[str]

    rod_names: List[str]
    rod_x_px: List[float]
    rod_x_mm: List[float]

    rod_y_min_px: List[float]
    rod_y_max_px: List[float]
    rod_y_min_mm: List[float]
    rod_y_max_mm: List[float]

    def to_dict(self) -> Dict:
        return {
            "ball_pos_calib_id": self.ball_pos_calib_id,
            "artifacts_dir": str(self.artifacts_dir),
            "rod_calib_id": self.rod_calib_id,
            "camera_calib_id": self.camera_calib_id,
            "rod_names": self.rod_names,
            "rod_x_px": self.rod_x_px,
            "rod_x_mm": self.rod_x_mm,
            "rod_y_min_px": self.rod_y_min_px,
            "rod_y_max_px": self.rod_y_max_px,
            "rod_y_min_mm": self.rod_y_min_mm,
            "rod_y_max_mm": self.rod_y_max_mm,
        }
