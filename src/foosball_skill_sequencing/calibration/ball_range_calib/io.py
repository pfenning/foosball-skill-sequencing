from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np

from .types import BallRangeCalibrationData


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_ball_range_calibration(
    artifacts_root: Path,
    data: BallRangeCalibrationData,
    annotated_images: dict[str, np.ndarray],
) -> Path:
    calib_dir = ensure_dir(artifacts_root / "calibrations" / data.calib_id)
    arrays_dir = ensure_dir(calib_dir / "arrays")
    images_dir = ensure_dir(calib_dir / "images_calibrated")

    np.save(arrays_dir / "ball_px.npy", data.ball_px)
    np.save(arrays_dir / "ball_mm.npy", data.ball_mm)
    np.save(arrays_dir / "ball_boxes_xyxy.npy", data.ball_boxes_xyxy)
    np.save(arrays_dir / "ball_boxes_xywh.npy", data.ball_boxes_xywh)
    np.save(arrays_dir / "ball_conf.npy", data.ball_conf)
    np.save(arrays_dir / "image_names.npy", np.asarray(data.image_names, dtype=object))
    np.save(arrays_dir / "case_order.npy", np.asarray(data.case_order, dtype=object))

    for name, img in annotated_images.items():
        cv2.imwrite(str(images_dir / name), img)

    metadata = data.to_metadata_dict()
    with (calib_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return calib_dir


def update_active_calibration_pointer(
    artifacts_root: Path,
    *,
    ball_calib_id: str | None = None,
    rod_calib_id: str | None = None,
) -> Path:
    registry_dir = ensure_dir(artifacts_root / "registry")
    pointer_path = registry_dir / "active_calibration_pointer.json"

    payload: dict[str, Any] = {}
    if pointer_path.exists():
        with pointer_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

    if ball_calib_id is not None:
        payload["ball_calib_id"] = ball_calib_id
    if rod_calib_id is not None:
        payload["rod_calib_id"] = rod_calib_id

    with pointer_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return pointer_path