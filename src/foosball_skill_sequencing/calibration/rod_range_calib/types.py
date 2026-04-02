from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RodRangeCalibrationData:
    calib_id: str
    source_dir: str
    rod_names: list[str]
    x_lines: np.ndarray
    rod_y_min_px: np.ndarray
    rod_y_max_px: np.ndarray
    rod_y_min_mm: np.ndarray
    rod_y_max_mm: np.ndarray
    rod_angle_zero_deg: np.ndarray
    image_names: list[str]
    camera_calib_id: str
    calibration_scope: str

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "calib_id": self.calib_id,
            "source_dir": self.source_dir,
            "rod_names": self.rod_names,
            "image_names": self.image_names,
            "camera_calib_id": self.camera_calib_id,
            "calibration_scope": self.calibration_scope,
            "x_lines_shape": list(self.x_lines.shape),
            "rod_y_min_px_shape": list(self.rod_y_min_px.shape),
            "rod_y_max_px_shape": list(self.rod_y_max_px.shape),
            "rod_y_min_mm_shape": list(self.rod_y_min_mm.shape),
            "rod_y_max_mm_shape": list(self.rod_y_max_mm.shape),
            "rod_angle_zero_deg_shape": list(self.rod_angle_zero_deg.shape),
            "angle_zero_source": "circular midpoint of rod_min.png and rod_max.png per rod",
        }