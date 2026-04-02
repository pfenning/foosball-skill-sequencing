from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict, Literal, Union
import numpy as np

# ---------- Basic IDs ----------

CalibrationId = str


# ---------- Run Spec & Metadata ----------

class LegacyImportSpec(TypedDict, total=False):
    cv_statedetection_path: str
    cv_functions_path: str
    cv_statedetection_module: str
    cv_functions_module: str


@dataclass(frozen=True)
class CalibrationRunSpec:
    """
    Values-only spec used by calibrator.py. Keep it minimal and serializable.

    Expected:
      - intrinsics_mtx: 3x3 list
      - dist: list/array
      - interpolation: "linear" | "nearest"
      - n_lines: number of x_lines to pick
      - method: string identifier (e.g. "calibration_2")
      - legacy: optional legacy import spec
    """
    method: str
    interpolation: str
    n_lines: int
    intrinsics_mtx: Optional[List[List[float]]] = None
    dist: Optional[List[float]] = None
    legacy: Optional[LegacyImportSpec] = None


@dataclass(frozen=True)
class CalibrationMetadata:
    """
    Stored alongside artifacts, for provenance & reproducibility.
    """
    calib_id: str
    method: str
    created_utc: str
    source_config_files: Dict[str, str]
    camera_meta: Dict[str, Any]
    image_shape_hw: List[int]
    interpolation: str
    notes: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None


# ---------- Artifact Layout ----------

@dataclass(frozen=True)
class CalibrationArtifacts:
    """
    Canonical layout under artifacts/calibrations/<calib_id>.

    Files are grouped into:
      - images/*.png
      - arrays/*.npy
      - json/*.json
      - metadata.json
    """
    root: Path

    # images
    base_raw_image: Path
    undistorted_points_image: Path
    base_calibrated_image: Path
    calibrated_points_image: Path
    calibrated_x_lines_image: Path
    preview_overlay_image: Path

    # arrays
    intrinsics_mtx_npy: Path
    dist_npy: Path
    camera_mtx_npy: Path
    homography_H_npy: Path
    undistort_map1_npy: Path
    undistort_map2_npy: Path
    combined_map_npy: Path
    x_lines_npy: Path

    # json
    roi_json: Path
    x_lines_json: Path
    H_points_json: Path
    homography_H_json: Path

    # metadata
    metadata_json: Path


# ---------- Calibration product (optional consumer-side type) ----------

@dataclass(frozen=True)
class CalibrationProduct:
    """
    If you want to load a complete calibration product later.
    """
    calib_id: str
    artifacts_dir: str  # <-- von CalibratedDevice erwartet

    intrinsics_mtx: List[List[float]]
    dist: List[float]
    camera_mtx: List[List[float]]
    roi: Dict[str, int]
    homography_H: List[List[float]]
    x_lines: List[int]
    H_points: List[List[int]]
    combined_map: np.ndarray

    metadata: Dict[str, Any]

    # maps are stored on disk; loading them is optional:
    undistort_map1_path: str
    undistort_map2_path: str
    combined_map_path: Optional[str] = None