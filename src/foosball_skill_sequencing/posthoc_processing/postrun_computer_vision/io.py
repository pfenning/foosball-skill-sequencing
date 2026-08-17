import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


def read_active_calibration_id(artifacts_root: Path, registry_relpath: Path) -> str:
    """
    Liest /artifacts/calibrations/registry/active_calibration_pointer.json.

    Erwartet ein JSON, das mindestens eins davon enthält:
      - {"camera_calib_id": "..."}  (neu)
      - {"active_calib_id": "..."}
      - {"calib_id": "..."}
      - {"pointer": "..."}  (interpretiert als calib-id oder Pfadfragment)
      - {"path": "artifacts/calibrations/<id>"} (id wird extrahiert)
    """
    p = artifacts_root / registry_relpath
    if not p.exists():
        raise FileNotFoundError(f"Active calibration pointer not found: {p}")

    obj = json.loads(p.read_text(encoding="utf-8"))

    for key in ("camera_calib_id", "active_calib_id", "calib_id"):
        if key in obj and isinstance(obj[key], str) and obj[key].strip():
            return obj[key].strip()

    for key in ("pointer", "path"):
        if key in obj and isinstance(obj[key], str) and obj[key].strip():
            val = obj[key].strip().rstrip("/\\")
            # falls es ein Pfad ist: .../calibrations/<id>
            parts = Path(val).parts
            if "calibrations" in parts:
                idx = list(parts).index("calibrations")
                if idx + 1 < len(parts):
                    return parts[idx + 1]
            # sonst als calib-id interpretieren
            return Path(val).name

    raise ValueError(f"Could not parse calib-id from: {p}")

#
# def read_active_rod_calibration_id(artifacts_root: Path, registry_relpath: Path) -> str:
#     """Liest die aktuell aktive Rod-(Translation/Nullwinkel)-Kalibrierung.
#
#     Erwartet i.d.R. {"rod_calib_id": "..."} in derselben Pointer-Datei.
#     """
#     p = artifacts_root / registry_relpath
#     if not p.exists():
#         raise FileNotFoundError(f"Active calibration pointer not found: {p}")
#
#     obj = json.loads(p.read_text(encoding="utf-8"))
#     # ===================== HIER NEU, Rest ist identisch zu anderer Funktion! (read_active_calibration_id)
#     rid = obj.get("rod_calib_id")
#     if isinstance(rid, str) and rid.strip():
#         return rid.strip()
#     # =====================
#     raise ValueError(f"Could not parse rod_calib_id from: {p}")


def _load_first_existing(arrays_dir: Path, candidates: Tuple[str, ...]) -> Optional[np.ndarray]:
    for name in candidates:
        p = arrays_dir / name
        if p.exists():
            return np.load(p, allow_pickle=False)
    return None


def load_calibration_arrays(artifacts_root: Path, calib_id: str) -> Dict[str, np.ndarray]:
    """
    Lädt Calibration-Arrays aus:
      /artifacts/calibrations/<calib-id>/arrays

    In deinem aktuellen Artefakt-Layout existieren typischerweise:
      - homography_H.npy (oder homography_H)
      - intrinsics_mtx.npy, camera_mtx.npy, dist.npy, undistort_map1.npy, undistort_map2.npy, combined_map.npy

    x_lines/o_m/ref_marker liegen aktuell NICHT hier -> werden extern zugespielt.
    """
    arrays_dir = artifacts_root / "calibrations" / calib_id / "arrays"
    if not arrays_dir.exists():
        raise FileNotFoundError(f"Calibration arrays dir not found: {arrays_dir}")

    out: Dict[str, np.ndarray] = {}

    # Homography (optional)
    H = _load_first_existing(arrays_dir, ("homography_H.npy", "homography_H", "homography.npy", "H.npy"))
    if H is not None:
        out["homography_H"] = H

    # Intrinsics / Distortion (optional)
    for k, names in {
        "intrinsics_mtx": ("intrinsics_mtx.npy", "intrinsics_mtx"),
        "camera_mtx": ("camera_mtx.npy", "camera_mtx"),
        "dist": ("dist.npy", "dist"),
        "undistort_map1": ("undistort_map1.npy", "undistort_map1"),
        "undistort_map2": ("undistort_map2.npy", "undistort_map2"),
        "combined_map": ("combined_map.npy", "combined_map"),
        "x_lines": ("x_lines.npy", "x_lines"),
    }.items():
        arr = _load_first_existing(arrays_dir, names)
        if arr is not None:
            out[k] = arr

    return out


def get_arrays_dir(artifacts_root: Path, calib_id: str) -> Path:
    return artifacts_root / "calibrations" / calib_id / "arrays"


