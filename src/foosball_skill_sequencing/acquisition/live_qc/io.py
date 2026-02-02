from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


def read_active_calibration_id(artifacts_root: Path, registry_relpath: Path) -> str:
    """
    Liest /artifacts/calibrations/registry/active_calibration_pointer.json.

    Erwartet ein JSON, das mindestens eins davon enthält:
      - {"active_calib_id": "..."}
      - {"calib_id": "..."}
      - {"pointer": "..."}  (interpretiert als calib-id oder Pfadfragment)
      - {"path": "artifacts/calibrations/<id>"} (id wird extrahiert)
    """
    p = artifacts_root / registry_relpath
    if not p.exists():
        raise FileNotFoundError(f"Active calibration pointer not found: {p}")

    obj = json.loads(p.read_text(encoding="utf-8"))

    for key in ("active_calib_id", "calib_id"):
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


def _load_first_existing(arrays_dir: Path, candidates: Tuple[str, ...]) -> Optional[np.ndarray]:
    for name in candidates:
        p = arrays_dir / name
        if p.exists():
            return np.load(p, allow_pickle=False)
    return None


def _load_x_lines_fallback(arrays_dir: Path) -> Optional[np.ndarray]:
    """
    Fallback: /artifacts/calibrations/<calib-id>/json/x_lines.json
    Erwartet typischerweise:
      - {"x_lines": [...]}
      - oder direkt eine Liste [...]
    """
    json_dir = arrays_dir.parent / "json"
    p = json_dir / "x_lines.json"
    if not p.exists():
        return None

    obj = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and "x_lines" in obj:
        data = obj["x_lines"]
    else:
        data = obj

    arr = np.asarray(data, dtype=np.int32).reshape(-1)
    return arr



def load_x_lines_json(artifacts_root: Path, calib_id: str) -> np.ndarray:
    """
    Lädt x_lines aus JSON.

    Priorität:
    1) artifacts/calibrations/<calib_id>/json/x_lines.json
    2) fallback: neueste artifacts/calibrations/*/json/x_lines.json (mtime)
    """

    artifacts_root = Path(artifacts_root)

    # --- 1) Primärer Pfad (aktives calib)
    primary = (
        artifacts_root
        / "calibrations"
        / calib_id
        / "json"
        / "x_lines.json"
    )

    if primary.exists():
        obj = json.loads(primary.read_text(encoding="utf-8"))
        data = obj["x_lines"] if isinstance(obj, dict) and "x_lines" in obj else obj
        return np.asarray(data, dtype=np.int32).reshape(-1)

    # --- 2) Fallback: suche alle x_lines.json
    candidates = list(
        (artifacts_root / "calibrations").glob("*/json/x_lines.json")
    )

    if not candidates:
        raise FileNotFoundError(
            f"No x_lines.json found. Tried primary path and fallback search in "
            f"{artifacts_root / 'calibrations'}"
        )

    # wähle die neueste Datei (legacy homography ist i.d.R. die jüngste)
    newest = max(candidates, key=lambda p: p.stat().st_mtime)

    obj = json.loads(newest.read_text(encoding="utf-8"))
    data = obj["x_lines"] if isinstance(obj, dict) and "x_lines" in obj else obj
    return np.asarray(data, dtype=np.int32).reshape(-1)

# def load_calibration_arrays(artifacts_root: Path, calib_id: str) -> Dict[str, np.ndarray]:
#     """
#     Lädt zentrale Calibration-Arrays aus:
#       /artifacts/calibrations/<calib-id>/arrays
#
#     Erwartete/unterstützte Dateinamen (robust gegen Variationen):
#       - x_lines: x_lines.npy | x_line.npy | xline.npy
#       - H: H.npy | homography.npy
#       - o_m_list_mid: o_m_list_mid.npy | o_m.npy | om_list_mid.npy
#       - ref_marker: ref_marker.npy | marker_ref.npy | translation_marker.npy
#       - line_width_px (optional): line_width.npy | line_width_px.npy
#     """
#     arrays_dir = artifacts_root / "calibrations" / calib_id / "arrays"
#     if not arrays_dir.exists():
#         raise FileNotFoundError(f"Calibration arrays dir not found: {arrays_dir}")
#
#     x_lines = _load_first_existing(arrays_dir, ("x_lines.npy", "x_line.npy", "xline.npy"))
#     if x_lines is None:
#         x_lines = _load_x_lines_fallback(arrays_dir)
#     if x_lines is None:
#         raise FileNotFoundError(
#             f"Missing x_lines (neither .npy in {arrays_dir} nor json/x_lines.json in {arrays_dir.parent / 'json'})"
#         )
#     H = _load_first_existing(arrays_dir, ("H.npy", "homography.npy"))
#     # H ist optional für diese QC (Translation/Rotation benötigen es nicht zwingend)
#
#     ### WIEDER EINKOMMENTIEREN  # TODO
#     # o_m_list_mid = _load_first_existing(arrays_dir, ("o_m_list_mid.npy", "o_m.npy", "om_list_mid.npy"))
#     # if o_m_list_mid is None:
#     #     raise FileNotFoundError(f"Missing o_m_list_mid array in {arrays_dir}")
#     # ref_marker = _load_first_existing(arrays_dir, ("ref_marker.npy", "marker_ref.npy", "translation_marker.npy"))
#     # if ref_marker is None:
#     #     raise FileNotFoundError(f"Missing ref_marker array in {arrays_dir}")
#
#     line_width = _load_first_existing(arrays_dir, ("line_width_px.npy", "line_width.npy"))
#     out: Dict[str, np.ndarray] = {
#         "x_lines": x_lines,
#         "o_m_list_mid": o_m_list_mid,
#         "ref_marker": ref_marker,
#     }
#     if H is not None:
#         out["H"] = H
#     if line_width is not None:
#         out["line_width_px"] = line_width
#
#     return out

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
    }.items():
        arr = _load_first_existing(arrays_dir, names)
        if arr is not None:
            out[k] = arr

    return out




def get_arrays_dir(artifacts_root: Path, calib_id: str) -> Path:
    return artifacts_root / "calibrations" / calib_id / "arrays"
