import json
from dataclasses import asdict
from pathlib import Path
from typing import Union, Any, Dict, List, Optional


import numpy as np
import cv2

from .types import CalibrationArtifacts, CalibrationId, CalibrationMetadata, CalibrationProduct


# ---------- Helpers ----------

def _ensure_parent_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)

def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)  # fallback (z.B. Path)

def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)  # <-- add
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )

def _save_png_unicode_safe(path: Path, img: np.ndarray) -> None:
    """
    Avoid cv2.imwrite() because it can fail on Windows/UNC with non-ASCII paths.
    Uses imencode + Path.write_bytes instead.
    """
    _ensure_parent_dir(path)

    # ensure uint8 + contiguous
    if img.dtype != np.uint8:
        img = img.astype(np.uint8, copy=False)
    if not img.flags["C_CONTIGUOUS"]:
        img = img.copy()

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"cv2.imencode failed for: {path}")
    path.write_bytes(buf.tobytes())


# ---------- Artifact Paths ----------

def artifacts_for(calib_id: CalibrationId, *, artifacts_root: Optional[Path] = None) -> CalibrationArtifacts:
    """
    Canonical folder: artifacts/calibrations/<calib_id>/
    """
    # root = Path("artifacts") / "calibrations" / str(calib_id)

    base = artifacts_root if artifacts_root is not None else Path("artifacts")
    root = base / "calibrations" / str(calib_id)

    img_dir = root / "images"
    arr_dir = root / "arrays"
    json_dir = root / "json"

    return CalibrationArtifacts(
        root=root,

        # images
        base_raw_image=img_dir / "base_raw.png",
        undistorted_points_image=img_dir / "undistorted_points.png",
        base_calibrated_image=img_dir / "base_calibrated.png",
        calibrated_points_image=img_dir / "calibrated_points.png",
        calibrated_x_lines_image=img_dir / "calibrated_x_lines.png",
        preview_overlay_image=img_dir / "preview_overlay.png",

        # arrays
        intrinsics_mtx_npy=arr_dir / "intrinsics_mtx.npy",
        dist_npy=arr_dir / "dist.npy",
        camera_mtx_npy=arr_dir / "camera_mtx.npy",
        homography_H_npy=arr_dir / "homography_H.npy",
        undistort_map1_npy=arr_dir / "undistort_map1.npy",
        undistort_map2_npy=arr_dir / "undistort_map2.npy",
        combined_map_npy=arr_dir / "combined_map.npy",
        x_lines_npy=arr_dir / "x_lines.npy",

        # json
        roi_json=json_dir / "roi.json",
        x_lines_json=json_dir / "x_lines.json",
        H_points_json=json_dir / "H_points.json",
        homography_H_json=json_dir / "homography_H.json",

        # metadata
        metadata_json=root / "metadata.json",
    )


# ---------- Save primitives ----------

def save_image(path: Path, img: np.ndarray) -> None:
    _save_png_unicode_safe(path, img)

def save_metadata(a: CalibrationArtifacts, meta: CalibrationMetadata) -> None:
    payload = asdict(meta)
    _write_json(a.metadata_json, payload)


# ---------- Save calibration bundle ----------

def save_calibration_arrays(
    a: CalibrationArtifacts,
    *,
    intrinsics_mtx: np.ndarray,
    dist: np.ndarray,
    camera_mtx: np.ndarray,
    roi: Dict[str, int],
    homography_H: np.ndarray,
    x_lines: List[int],
    H_points: List[List[int]],
    undistort_map1: np.ndarray,
    undistort_map2: np.ndarray,
    combined_map: np.ndarray,
) -> None:
    """
    Persist numeric arrays (npy) + lightweight json sidecars.

    Conventions:
      - npy files store numerical data exactly
      - json files store lists/ints for human readability
    """
    # arrays
    _ensure_parent_dir(a.intrinsics_mtx_npy)
    np.save(a.intrinsics_mtx_npy, np.asarray(intrinsics_mtx))
    np.save(a.dist_npy, np.asarray(dist))
    np.save(a.camera_mtx_npy, np.asarray(camera_mtx))
    np.save(a.homography_H_npy, np.asarray(homography_H))
    np.save(a.undistort_map1_npy, np.asarray(undistort_map1))
    np.save(a.undistort_map2_npy, np.asarray(undistort_map2))
    np.save(a.combined_map_npy, np.asarray(combined_map))
    np.save(a.x_lines_npy, np.asarray(x_lines, dtype=np.int32))

    # json sidecars
    _write_json(a.roi_json, {"roi": {k: int(v) for k, v in roi.items()}})
    _write_json(a.x_lines_json, {"x_lines": [int(x) for x in x_lines]})
    # H_points must be List[List[int]] (pairs)
    # hp_norm: List[List[int]] = []
    # for pt in ([] if H_points is None else H_points):
        # if isinstance(pt, (list, tuple)) and len(pt) >= 2:
        #     hp_norm.append([int(pt[0]), int(pt[1])])
        # elif isinstance(pt, dict) and "x" in pt and "y" in pt:
        #     hp_norm.append([int(pt["x"]), int(pt["y"])])
        # else:
        #     raise TypeError(f"Invalid H_point entry: {pt!r}")
    hp_norm = []
    for pt in (H_points or []):
        arr = np.asarray(pt, dtype=float).reshape(-1)  # <- flatten alles
        if arr.size < 2:
            continue
        hp_norm.append([int(round(arr[0])), int(round(arr[1]))])

    _write_json(a.H_points_json, {"H_points": hp_norm})
    # Homography H als JSON (analog zu x_lines.json und H_points.json)
    H_list = np.asarray(homography_H, dtype=float).tolist()
    _write_json(a.homography_H_json, {"homography_H": H_list})


def _p(root: Path, *parts: str) -> Path:
    return root.joinpath(*parts)


def _first_existing(*candidates: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"None of the candidate files exist: {[str(c) for c in candidates]}")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_calibration_product(calib_dir: Union[str, Path]) -> CalibrationProduct:
    """
    Load a calibration product from artifacts/calibrations/<CALIB_ID>/...

    Supports NEW layout:
      <calib_dir>/
        arrays/*.npy
        json/*.json
        images/*.png
        metadata.json

    And tolerates OLD layout (files directly under calib_dir).
    """
    root = Path(calib_dir)

    # --- locate files (new layout first, then fallback to old layout) ---
    camera_mtx_npy = _first_existing(
        _p(root, "arrays", "camera_mtx.npy"),
        _p(root, "camera_mtx.npy"),
    )
    combined_map_npy = _first_existing(
        _p(root, "arrays", "combined_map.npy"),
        _p(root, "combined_map.npy"),
    )
    dist_npy = _first_existing(
        _p(root, "arrays", "dist.npy"),
        _p(root, "dist.npy"),
    )
    homography_H_npy = _first_existing(
        _p(root, "arrays", "homography_H.npy"),
        _p(root, "homography_H.npy"),
    )
    intrinsics_mtx_npy = _first_existing(
        _p(root, "arrays", "intrinsics_mtx.npy"),
        _p(root, "intrinsics_mtx.npy"),
    )
    undistort_map1_npy = _first_existing(
        _p(root, "arrays", "undistort_map1.npy"),
        _p(root, "undistort_map1.npy"),
    )
    undistort_map2_npy = _first_existing(
        _p(root, "arrays", "undistort_map2.npy"),
        _p(root, "undistort_map2.npy"),
    )


    roi_json = _first_existing(
        _p(root, "json", "roi.json"),
        _p(root, "roi.json"),
    )
    x_lines_json = _first_existing(
        _p(root, "json", "x_lines.json"),
        _p(root, "x_lines.json"),
    )
    H_points_json = _first_existing(
        _p(root, "json", "H_points.json"),
        _p(root, "H_points.json"),
    )

    # --- load numeric data (as python lists for the dataclass) ---
    intrinsics_mtx = np.load(intrinsics_mtx_npy).tolist()
    dist = np.load(dist_npy).reshape(-1).tolist()
    camera_mtx = np.load(camera_mtx_npy).tolist()
    homography_H = np.load(homography_H_npy).tolist()
    combined_map = np.load(combined_map_npy).tolist()

    # --- load json sidecars ---
    roi_payload = _read_json(roi_json)
    # support {"roi": {...}} (new) and raw dict (legacy)
    roi = roi_payload.get("roi", roi_payload)
    roi = {k: int(v) for k, v in roi.items()}

    x_payload = _read_json(x_lines_json)
    x_lines = x_payload.get("x_lines", x_payload)
    x_lines = [int(x) for x in x_lines]

    hp_payload = _read_json(H_points_json)
    H_points = hp_payload.get("H_points", hp_payload)

    # normalize H_points => List[List[int]]
    hp_norm: List[List[int]] = []
    for pt in H_points or []:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            hp_norm.append([int(pt[0]), int(pt[1])])
        elif isinstance(pt, dict) and "x" in pt and "y" in pt:
            hp_norm.append([int(pt["x"]), int(pt["y"])])
        else:
            raise TypeError(f"Invalid H_point entry: {pt!r}")

    calib_id = root.name  # folder name is the canonical id
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    return CalibrationProduct(
        calib_id=calib_id,
        artifacts_dir=str(root),

        intrinsics_mtx=intrinsics_mtx,
        dist=dist,
        camera_mtx=camera_mtx,
        roi=roi,
        homography_H=homography_H,
        x_lines=x_lines,
        H_points=hp_norm,
        combined_map=combined_map,

        metadata=metadata,

        undistort_map1_path=str(undistort_map1_npy),
        undistort_map2_path=str(undistort_map2_npy),
        combined_map_path=str(combined_map_npy),
        # metadata_path=str((root / "metadata.json")),
    )
