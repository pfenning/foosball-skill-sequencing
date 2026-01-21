"""
Ziel: stabile, getypte Schnittstellen (Pydantic/dataclasses), keine Globals.
    CalibrationSessionConfig
        camera config ref (z. B. configs/camera/active.yaml)
        intrinsics source (pfad/artefakt-id)
        number of rods / expected x_lines count (z. B. 5)
        interpolation mode (nearest/linear) – Legacy hat beide
        CV_statedetection
    CalibrationResult
        H: np.ndarray (3x3)
        x_lines: list[int]
        mtx/dist/camera_mtx/roi
        undistort_map1/map2
        combined_map (HxWx2 float32/int16, analog Legacy)
        CV_statedetection
        base_image_raw_path, base_image_calibrated_path
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, List, Literal
import numpy as np


CalibrationMethod = Literal["homography_manual_legacy"]


@dataclass(frozen=True)
class CalibrationId:
    """String wrapper für konsistente IDs (z.B. 'calib_2026-01-21T12-34-56Z_homography_manual_legacy')."""
    value: str

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class CalibrationArtifacts:
    """
    File layout innerhalb artifacts/calibrations/<calib_id>/
    (maschinenlesbar + menschenlesbar).
    """
    root: Path

    # Evidence images
    base_raw_image: Path
    base_calibrated_image: Path
    preview_overlay_image: Path

    # Arrays
    intrinsics_mtx: Path
    dist: Path
    camera_mtx: Path
    roi_json: Path

    homography_H: Path
    homography_H_json: Path
    x_lines_json: Path

    H_points_json: Path

    undistort_map1: Path
    undistort_map2: Path
    combined_map: Path

    # Metadata
    metadata_json: Path
    metadata_yaml: Path


@dataclass(frozen=True)
class CalibrationMetadata:
    """
    Provenance/Metadaten zur Nachvollziehbarkeit. Klein, JSON/YAML-serialisierbar.
    """
    calib_id: str
    method: str
    created_utc: str

    source_config_files: Dict[str, str]  # Referenzen auf verwendete Config-Dateien
    camera_meta: Dict[str, Any]          # serial/model/vendor etc. aus camera adapter
    image_shape_hw: List[int]            # [h, w]
    interpolation: str                   # "linear" oder "nearest"

    notes: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None


@dataclass
class CalibrationProduct:
    """
    Vollständiges Kalibrierungsprodukt:
      - base raw + calibrated images
      - H, x_lines
      - intrinsics/dist + undistort maps
      - combined_map (undistort + homography)
      - metadata
    """
    calib_id: str
    artifacts_dir: str

    H: Any
    x_lines: List[int]

    H_points: List[List[int]]

    intrinsics_mtx: Any
    dist: Any
    camera_mtx: Any
    roi: Dict[str, Any]

    undistort_map1: Any
    undistort_map2: Any
    combined_map: Any

    base_raw_image_path: str
    base_calibrated_image_path: str
    preview_overlay_image_path: str

    metadata: Dict[str, Any]


@dataclass(frozen=True)
class LegacyImportSpec:
    """
    Wie die Legacy zu importieren ist:
      - entweder via Pfad zu CV_statedetection.py + cv_functions.py (empfohlen)
      - oder via Modulpfade (wenn eure Legacy als Package installiert ist)
    """
    cv_statedetection_path: Optional[Path] = None
    cv_functions_path: Optional[Path] = None

    cv_statedetection_module: Optional[str] = None
    cv_functions_module: Optional[str] = None


@dataclass(frozen=True)
class CalibrationRunSpec:
    method: CalibrationMethod = "homography_manual_legacy"
    n_lines: int = 5
    interpolation: str = "linear"

    # Direktwerte (Pflicht in deiner gewählten Variante)
    intrinsics_mtx: Optional[np.ndarray] = None
    dist: Optional[np.ndarray] = None

    # Optional (bei values-only typischerweise ungenutzt)
    intrinsics_mtx_path: Optional[Path] = None
    dist_path: Optional[Path] = None

    legacy: Any = None