from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .types import RodRangeCalibrationData


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def load_rod_calibration_arrays(*, rod_calib_id: str, artifacts_root: Path) -> dict[str, np.ndarray]:
    arrays_dir = artifacts_root / "calibrations" / rod_calib_id / "arrays"
    if not arrays_dir.exists():
        raise FileNotFoundError(f"Rod calibration arrays directory not found: {arrays_dir}")

    out: dict[str, np.ndarray] = {}
    for path in arrays_dir.glob("*.npy"):
        out[path.stem] = np.load(path, allow_pickle=True)
    return out


def save_rod_range_calibration(
    artifacts_root: Path,
    data: RodRangeCalibrationData,
    annotated_images: dict[str, np.ndarray],
) -> Path:
    calib_dir = ensure_dir(artifacts_root / "calibrations" / data.calib_id)
    arrays_dir = ensure_dir(calib_dir / "arrays")
    images_dir = ensure_dir(calib_dir / "images_calibrated")

    np.save(arrays_dir / "x_lines.npy", data.x_lines)
    np.save(arrays_dir / "rod_y_min_px.npy", data.rod_y_min_px)
    np.save(arrays_dir / "rod_y_max_px.npy", data.rod_y_max_px)
    np.save(arrays_dir / "rod_y_min_mm.npy", data.rod_y_min_mm)
    np.save(arrays_dir / "rod_y_max_mm.npy", data.rod_y_max_mm)
    np.save(arrays_dir / "rod_angle_zero_deg.npy", data.rod_angle_zero_deg)
    np.save(arrays_dir / "rod_names.npy", np.asarray(data.rod_names, dtype=np.str_))
    np.save(arrays_dir / "image_names.npy", np.asarray(data.image_names, dtype=np.str_))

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