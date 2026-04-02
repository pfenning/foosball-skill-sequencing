from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BallRangeCalibrationData:
    calib_id: str
    source_dir: str
    image_names: list[str]
    ball_px: np.ndarray          # shape (4, 2)   -> [x_c, y_c]
    ball_mm: np.ndarray          # shape (4, 2)   -> [x_mm, y_mm]
    ball_boxes_xyxy: np.ndarray  # shape (4, 4)   -> [x_min, y_min, x_max, y_max]
    ball_boxes_xywh: np.ndarray  # shape (4, 4)   -> [x_c, y_c, w, h]
    ball_conf: np.ndarray        # shape (4,)
    case_order: list[str]
    camera_calib_id: str

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "calib_id": self.calib_id,
            "source_dir": self.source_dir,
            "image_names": self.image_names,
            "case_order": self.case_order,
            "camera_calib_id": self.camera_calib_id,
            "ball_px_shape": list(self.ball_px.shape),
            "ball_mm_shape": list(self.ball_mm.shape),
            "ball_boxes_xyxy_shape": list(self.ball_boxes_xyxy.shape),
            "ball_boxes_xywh_shape": list(self.ball_boxes_xywh.shape),
            "ball_conf_shape": list(self.ball_conf.shape),
        }