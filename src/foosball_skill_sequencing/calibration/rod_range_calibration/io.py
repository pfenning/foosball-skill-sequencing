from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from foosball_skill_sequencing.common.paths import artifacts_dir, ensure_dir


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def rod_artifacts_dir(rod_calib_id: str, *, artifacts_root: Optional[Path] = None) -> Path:
    base = artifacts_root if artifacts_root is not None else artifacts_dir()
    return base / "calibrations" / str(rod_calib_id)


def save_rod_calibration(
    *,
    rod_calib_id: str,
    y_min_px: np.ndarray,
    y_max_px: np.ndarray,
    y_min_mm: np.ndarray,
    y_max_mm: np.ndarray,
    angle_zero_deg: np.ndarray,
    camera_calib_id: Optional[str] = None,
    artifacts_root: Optional[Path] = None,
) -> Path:
    """Speichert die Rod-Kalibrierung als Artifact.

    Layout:
      artifacts/calibrations/<rod_calib_id>/
        arrays/
          rod_y_min_px.npy
          rod_y_max_px.npy
          rod_y_min_mm.npy
          rod_y_max_mm.npy
          rod_angle_zero_deg.npy
        metadata.json
    """

    root = rod_artifacts_dir(rod_calib_id, artifacts_root=artifacts_root)
    arr_dir = root / "arrays"
    ensure_dir(arr_dir)

    np.save(arr_dir / "rod_y_min_px.npy", np.asarray(y_min_px, dtype=np.float32))
    np.save(arr_dir / "rod_y_max_px.npy", np.asarray(y_max_px, dtype=np.float32))
    np.save(arr_dir / "rod_y_min_mm.npy", np.asarray(y_min_mm, dtype=np.float32))
    np.save(arr_dir / "rod_y_max_mm.npy", np.asarray(y_max_mm, dtype=np.float32))
    np.save(arr_dir / "rod_angle_zero_deg.npy", np.asarray(angle_zero_deg, dtype=np.float32))

    meta = {
        "rod_calib_id": str(rod_calib_id),
        "camera_calib_id": str(camera_calib_id) if camera_calib_id else None,
        "n_rods": int(np.asarray(y_min_px).reshape(-1).shape[0]),
        "files": {
            "rod_y_min_px": "arrays/rod_y_min_px.npy",
            "rod_y_max_px": "arrays/rod_y_max_px.npy",
            "rod_y_min_mm": "arrays/rod_y_min_mm.npy",
            "rod_y_max_mm": "arrays/rod_y_max_mm.npy",
            "rod_angle_zero_deg": "arrays/rod_angle_zero_deg.npy",
        },
    }
    (root / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return root


def load_rod_calibration_arrays(
    *,
    rod_calib_id: str,
    artifacts_root: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    root = rod_artifacts_dir(rod_calib_id, artifacts_root=artifacts_root)
    arr_dir = root / "arrays"
    if not arr_dir.exists():
        raise FileNotFoundError(f"Rod calibration arrays dir not found: {arr_dir}")

    out: Dict[str, np.ndarray] = {}
    for k, fname in {
        "rod_y_min_px": "rod_y_min_px.npy",
        "rod_y_max_px": "rod_y_max_px.npy",
        "rod_y_min_mm": "rod_y_min_mm.npy",
        "rod_y_max_mm": "rod_y_max_mm.npy",
        "rod_angle_zero_deg": "rod_angle_zero_deg.npy",
    }.items():
        p = arr_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing rod calibration array: {p}")
        out[k] = np.load(p, allow_pickle=False)
    return out
