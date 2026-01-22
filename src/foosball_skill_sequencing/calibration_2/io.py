"""
Ziel: deterministisches, maschinen- und menschenlesbares Speichern.
    Speichern Arrays:
        *.npy für H, mtx, dist, map1/map2, combined_map
    Speichern Metadata:
        meta.yaml oder meta.json (Pydantic .model_dump()), mit:
        calib_id, datetime, operator, camera serial, config snapshot refs
        image shape, roi, interpolation
        x_lines (Liste)
    Speichern Bilder:
        base_raw.png
        base_calibrated.png
        optional preview_overlay.png (QC: z. B. eingezeichnete x_lines + ROI)
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None  # type: ignore

import cv2

from .types import CalibrationArtifacts, CalibrationId, CalibrationMetadata, CalibrationProduct
from foosball_skill_sequencing.common.paths import (
    calibration_artifacts_dir,
    ensure_dir,
)


def artifacts_for(calib_id: CalibrationId) -> CalibrationArtifacts:
    root = calibration_artifacts_dir() / str(calib_id)
    ensure_dir(root)

    return CalibrationArtifacts(
        root=root,
        base_raw_image=root / "base_raw.png",
        base_calibrated_image=root / "base_calibrated.png",
        preview_overlay_image=root / "preview_overlay.png",
        intrinsics_mtx=root / "intrinsics_mtx.npy",
        dist=root / "dist.npy",
        camera_mtx=root / "camera_mtx.npy",
        roi_json=root / "roi.json",
        homography_H=root / "homography_H.npy",
        homography_H_json=root / "homography_H.json",
        x_lines_json=root / "x_lines.json",
        H_points_json=root / "H_points.json",
        undistort_map1=root / "undistort_map1.npy",
        undistort_map2=root / "undistort_map2.npy",
        combined_map=root / "combined_map.npy",
        metadata_json=root / "metadata.json",
        metadata_yaml=root / "metadata.yaml",
    )


def save_image(path: Path, img: np.ndarray) -> None:
    ensure_dir(path.parent)
    ok = cv2.imwrite(str(path), img)
    if not ok:
        raise IOError(f"cv2.imwrite failed for: {path}")


def save_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_yaml(path: Path, payload: Any) -> None:
    if yaml is None:
        # YAML optional: wenn nicht vorhanden, ignorieren wir und sichern nur JSON.
        return
    ensure_dir(path.parent)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def save_calibration_arrays(
    a: CalibrationArtifacts,
    *,
    intrinsics_mtx: np.ndarray,
    dist: np.ndarray,
    camera_mtx: np.ndarray,
    roi: Dict[str, Any],
    homography_H: np.ndarray,
    x_lines: List[int],
    H_points: List[List[int]],
    undistort_map1: np.ndarray,
    undistort_map2: np.ndarray,
    combined_map: np.ndarray,
) -> None:
    np.save(a.intrinsics_mtx, intrinsics_mtx)
    np.save(a.dist, dist)
    np.save(a.camera_mtx, camera_mtx)
    save_json(a.roi_json, roi)

    np.save(a.homography_H, homography_H)
    save_json(a.homography_H_json, {"H": homography_H.tolist()})
    save_json(a.x_lines_json, {"x_lines": x_lines})

    save_json(a.H_points_json, {"H_points": H_points})

    np.save(a.undistort_map1, undistort_map1)
    np.save(a.undistort_map2, undistort_map2)
    np.save(a.combined_map, combined_map)


def save_metadata(a: CalibrationArtifacts, meta: CalibrationMetadata) -> None:
    payload = {
        "calib_id": meta.calib_id,
        "method": meta.method,
        "created_utc": meta.created_utc,
        "source_config_files": meta.source_config_files,
        "camera_meta": meta.camera_meta,
        "image_shape_hw": meta.image_shape_hw,
        "interpolation": meta.interpolation,
        "notes": meta.notes,
        "extra": meta.extra,
    }
    save_json(a.metadata_json, payload)
    save_yaml(a.metadata_yaml, payload)

def _normalize_H_points(H_points):
    hp: list[list[int]] = []
    for pt in H_points or []:
        # erwarteter Fall: [x, y]
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            hp.append([int(pt[0]), int(pt[1])])
        # optional tolerieren: {"x":..., "y":...}
        elif isinstance(pt, dict) and "x" in pt and "y" in pt:
            hp.append([int(pt["x"]), int(pt["y"])])
        else:
            raise TypeError(f"Invalid H_point entry: {pt!r}")
    return hp


def load_calibration_product(calib_dir: Path) -> CalibrationProduct:
    """
    Lädt ein vollständiges Kalibrierungsprodukt aus artifacts/calibrations/<calib_id>/.
    """
    calib_id = calib_dir.name
    a = artifacts_for(CalibrationId(calib_id))

    meta = json.loads(a.metadata_json.read_text(encoding="utf-8"))

    intrinsics_mtx = np.load(a.intrinsics_mtx)
    dist = np.load(a.dist)
    camera_mtx = np.load(a.camera_mtx)
    roi = json.loads(a.roi_json.read_text(encoding="utf-8"))

    H = np.load(a.homography_H)
    x_lines = json.loads(a.x_lines_json.read_text(encoding="utf-8"))["x_lines"]

    H_points = json.loads(a.H_points_json.read_text(encoding="utf-8")).get("H_points", [])
    H_points = _normalize_H_points(H_points)

    undistort_map1 = np.load(a.undistort_map1)
    undistort_map2 = np.load(a.undistort_map2)
    combined_map = np.load(a.combined_map)

    return CalibrationProduct(
        calib_id=calib_id,
        artifacts_dir=str(a.root),
        H=H,
        x_lines=list(map(int, x_lines)),
        H_points=H_points,
        intrinsics_mtx=intrinsics_mtx,
        dist=dist,
        camera_mtx=camera_mtx,
        roi=roi,
        undistort_map1=undistort_map1,
        undistort_map2=undistort_map2,
        combined_map=combined_map,
        base_raw_image_path=str(a.base_raw_image),
        base_calibrated_image_path=str(a.base_calibrated_image),
        preview_overlay_image_path=str(a.preview_overlay_image),
        metadata=meta,
    )
